from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.preprocessing import FunctionTransformer


VARIANT = 1
DATA_DIR = Path("data") / f"variant_{VARIANT}"
REFERENCE_RE = re.compile(r"\bRef\s+[^,.;\s]+,\s*desk\s+\S+.*$", flags=re.IGNORECASE)
TOPICS = ["billing", "network", "device", "account"]
PRESERVED_STOPWORDS = {
    "against",
    "down",
    "it",
    "less",
    "more",
    "never",
    "no",
    "nor",
    "not",
    "nothing",
    "off",
    "same",
    "up",
    "very",
    "without",
}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - PRESERVED_STOPWORDS)


def remove_reference_lines(texts) -> np.ndarray:
    if isinstance(texts, pd.DataFrame):
        source = texts["text"]
    elif isinstance(texts, pd.Series):
        source = texts
    else:
        source = pd.Series(texts)
    return source.fillna("").map(
        lambda value: REFERENCE_RE.sub("", str(value)).strip()
    ).to_numpy()


def build_pipeline(classifier, use_characters: bool) -> Pipeline:
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        stop_words=STOP_WORDS,
    )
    if use_characters:
        vectorizer = FeatureUnion(
            [
                ("word", word_vectorizer),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
            ]
        )
    else:
        vectorizer = word_vectorizer
    return Pipeline(
        [
            ("remove_reference", FunctionTransformer(remove_reference_lines, validate=False)),
            ("tfidf", vectorizer),
            ("classifier", classifier),
        ]
    )


def inspect_reference_codes(train: pd.DataFrame, test: pd.DataFrame) -> None:
    extraction = re.compile(
        r"\bRef\s+([^,.;\s]+),\s*desk\s+(\S+)",
        flags=re.IGNORECASE,
    )
    train_codes = train["text"].str.extract(extraction, expand=True)
    test_codes = test["text"].str.extract(extraction, expand=True)
    train_codes.columns = ["reference_code", "desk_code"]
    test_codes.columns = ["reference_code", "desk_code"]
    if train_codes.isna().any().any() or test_codes.isna().any().any():
        raise ValueError("Reference line was not found in every message")

    reference_topic = pd.crosstab(
        train_codes["desk_code"].str.upper(),
        train["topic"],
        margins=True,
    )
    print("Training desk-code association with topic (counts):")
    print(reference_topic.to_string())
    print("\nTraining desk-code proportions by topic:")
    print(pd.crosstab(train["topic"], train_codes["desk_code"].str.upper(), normalize="index").round(3).to_string())
    print("\nUnlabeled test desk-code distribution (counts and proportions):")
    test_counts = test_codes["desk_code"].str.upper().value_counts().sort_index()
    test_distribution = pd.DataFrame(
        {"count": test_counts, "proportion": test_counts / len(test)}
    )
    print(test_distribution.round(3).to_string())

    cleaned_train = remove_reference_lines(train["text"])
    cleaned_test = remove_reference_lines(test["text"])
    leftovers = [
        row
        for row in np.concatenate([cleaned_train, cleaned_test])
        if re.search(r"\bRef\b|\bdesk\b", row, flags=re.IGNORECASE)
    ]
    if leftovers:
        raise ValueError("A reference or desk line remained after cleaning")
    print(
        f"\nReference removal check: removed all {len(train)} train and "
        f"{len(test)} test reference lines, including any trailing label text."
    )


def inspect_training_labels(train: pd.DataFrame, cleaned_texts: np.ndarray) -> None:
    grouped = pd.DataFrame(
        {"clean_text": cleaned_texts, "topic": train["topic"].to_numpy()}
    )
    topic_counts = grouped.groupby("clean_text")["topic"].nunique()
    conflicting = topic_counts[topic_counts > 1]
    duplicate_groups = int((grouped["clean_text"].value_counts() > 1).sum())
    print(
        f"\nTraining label/duplicate review: {duplicate_groups} exact repeated "
        f"cleaned-text groups; {len(conflicting)} groups have conflicting topics."
    )
    if not conflicting.empty:
        print("Conflicting repeated bodies (potential mislabeled examples):")
        for body in conflicting.index:
            print(
                f"- topics={grouped.loc[grouped['clean_text'] == body, 'topic'].value_counts().to_dict()}: "
                f"{body}"
            )
    print(
        "These rows are flagged for review, not relabeled automatically: duplicate "
        "records alone do not prove which label is wrong."
    )

    service_phrases = [
        "please answer as soon as possible",
        "thank you in advance",
        "it is really frustrating",
        "i called last week about this",
        "nothing changed since then",
        "this started yesterday",
        "i already restarted everything",
        "i have been a customer for years",
        "my neighbour has the same problem",
        "can someone check it",
    ]
    print("\nRecurring service phrases and topic counts (after reference removal):")
    for phrase in service_phrases:
        mask = pd.Series(cleaned_texts).str.contains(re.escape(phrase), case=False)
        if mask.any():
            print(f"{phrase!r}: n={int(mask.sum())}, topics={train.loc[mask, 'topic'].value_counts().to_dict()}")


def make_model_specs():
    return {
        "word_tfidf_logistic": (LogisticRegression(C=2.0, max_iter=2000, random_state=42), False),
        "word_tfidf_linear_svc": (LinearSVC(C=1.0, random_state=42), False),
        "word_char_tfidf_linear_svc": (LinearSVC(C=1.0, random_state=42), True),
    }


def evaluate_models(
    texts: np.ndarray,
    labels: pd.Series,
    groups: np.ndarray,
):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(texts, labels, groups))
    results = {}
    print("\nGrouped validation: StratifiedGroupKFold(5); identical cleaned bodies stay together.")
    for name, (classifier, use_characters) in make_model_specs().items():
        fold_scores = []
        for train_indices, validation_indices in splits:
            pipeline = build_pipeline(classifier, use_characters)
            pipeline.fit(texts[train_indices], labels.iloc[train_indices])
            predictions = pipeline.predict(texts[validation_indices])
            fold_scores.append(
                f1_score(
                    labels.iloc[validation_indices],
                    predictions,
                    labels=TOPICS,
                    average="macro",
                    zero_division=0,
                )
            )
        results[name] = (float(np.mean(fold_scores)), float(np.std(fold_scores, ddof=1)))
        print(
            f"{name}: macro-F1={results[name][0]:.4f} "
            f"+/- {results[name][1]:.4f}; folds={np.round(fold_scores, 4).tolist()}"
        )
    return results


def assert_no_desk_codes(feature_names: np.ndarray) -> None:
    code_pattern = re.compile(
        r"(?<![a-z0-9])(?:k4|r7|t9|m2)(?![a-z0-9])",
        flags=re.IGNORECASE,
    )
    found = [feature for feature in feature_names if code_pattern.search(feature)]
    if found:
        raise ValueError(f"Desk codes leaked into the fitted vocabulary: {found[:10]}")


def print_top_words(pipeline: Pipeline) -> None:
    classifier = pipeline.named_steps["classifier"]
    vectorizer = pipeline.named_steps["tfidf"]
    if isinstance(vectorizer, FeatureUnion):
        word_features = vectorizer.transformer_list[0][1].get_feature_names_out()
        word_count = len(word_features)
        names = vectorizer.get_feature_names_out()
        assert_no_desk_codes(names)
        weights = classifier.coef_[:, :word_count]
    else:
        word_features = vectorizer.get_feature_names_out()
        assert_no_desk_codes(word_features)
        weights = classifier.coef_

    print("\nTop 10 positive unigram weights for each one-vs-rest topic:")
    for topic_index, topic in enumerate(classifier.classes_):
        unigram_indices = np.array(
            [index for index, feature in enumerate(word_features) if " " not in feature]
        )
        top_indices = unigram_indices[
            np.argsort(weights[topic_index, unigram_indices])[-10:][::-1]
        ]
        top_words = [
            (word_features[index], float(weights[topic_index, index]))
            for index in top_indices
        ]
        print(f"{topic}: {top_words}")
        bigram_indices = np.array(
            [index for index, feature in enumerate(word_features) if " " in feature]
        )
        top_bigrams = bigram_indices[
            np.argsort(weights[topic_index, bigram_indices])[-5:][::-1]
        ]
        print(
            f"  top 5 bigrams: "
            f"{[(word_features[i], round(float(weights[topic_index, i]), 4)) for i in top_bigrams]}"
        )

    if isinstance(vectorizer, FeatureUnion):
        char_features = vectorizer.transformer_list[1][1].get_feature_names_out()
        char_weights = classifier.coef_[:, word_count:]
        print("\nTop character n-grams (supplementary morphology/spelling cues):")
        for topic_index, topic in enumerate(classifier.classes_):
            top_indices = np.argsort(char_weights[topic_index])[-5:][::-1]
            print(
                f"{topic}: "
                f"{[(char_features[i], round(float(char_weights[topic_index, i]), 4)) for i in top_indices]}"
            )
    print(
        f"Vocabulary verified: {len(word_features)} word features; no desk codes present. "
    )
    print(
        "The strongest word cues should correspond to ticket content for each topic; "
        "common function words were removed but negation terms were retained."
    )


def main() -> None:
    train = pd.read_csv(DATA_DIR / "messages_train.csv")
    test = pd.read_csv(DATA_DIR / "messages_test.csv")
    if train[["message_id", "text", "topic"]].isna().any().any() or test[["message_id", "text"]].isna().any().any():
        raise ValueError("Message IDs, text, and training topics must not be missing")
    if train["message_id"].duplicated().any() or test["message_id"].duplicated().any():
        raise ValueError("Message IDs must be unique within each file")
    if set(train["topic"]) != set(TOPICS):
        raise ValueError(f"Unexpected training topics: {sorted(train['topic'].unique())}")

    print(f"Variant: {VARIANT}; train rows: {len(train)}; test rows: {len(test)}")
    inspect_reference_codes(train, test)

    clean_train = remove_reference_lines(train["text"])
    clean_test = remove_reference_lines(test["text"])
    inspect_training_labels(train, clean_train)
    groups = pd.factorize(clean_train, sort=True)[0]

    results = evaluate_models(clean_train, train["topic"], groups)
    selected_name = max(results, key=lambda name: results[name][0])
    classifier, use_characters = make_model_specs()[selected_name]
    print(
        f"\nSelected model: {selected_name}; "
        f"grouped CV macro-F1={results[selected_name][0]:.4f} "
        f"+/- {results[selected_name][1]:.4f}."
    )
    final_pipeline = build_pipeline(classifier, use_characters)
    final_pipeline.fit(clean_train, train["topic"])
    predicted_topics = final_pipeline.predict(clean_test)

    output = pd.DataFrame(
        {"message_id": test["message_id"], "topic": predicted_topics}
    )
    if len(output) != len(test) or output["message_id"].nunique() != len(test):
        raise ValueError("Each test message must appear exactly once in topics.csv")
    if not set(output["topic"]) <= set(TOPICS):
        raise ValueError(f"Model predicted unknown topics: {set(output['topic']) - set(TOPICS)}")
    output.to_csv("topics.csv", index=False)
    print(f"Wrote topics.csv with {len(output)} unique test message IDs.")
    print_top_words(final_pipeline)


if __name__ == "__main__":
    main()
