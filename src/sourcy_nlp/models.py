"""Train-only gazetteer baseline and conditional random field."""
from collections import Counter
import math
import unicodedata
import regex
from .core import LABELS, YEAR, bio, decode, tokenize


def norm(s):
    return unicodedata.normalize("NFKC", s).casefold()


def features(tokens, i):
    word = tokens[i][0]
    w = norm(word)
    def local(j, prefix):
        if j < 0 or j >= len(tokens):
            return {prefix + "boundary": True}
        raw = tokens[j][0]
        low = norm(raw)
        return {prefix + "word": low, prefix + "prefix2": low[:2],
                prefix + "suffix2": low[-2:], prefix + "digit": raw.isdigit()}
    script = "arabic" if regex.search(r"\p{Script=Arabic}", word) else "latin" if regex.search(r"\p{Script=Latin}", word) else "other"
    f = {"bias": 1.0, "word": w, "prefix2": w[:2], "prefix3": w[:3],
         "suffix2": w[-2:], "suffix3": w[-3:], "shape": "".join("d" if c.isdigit() else "X" if c.isupper() else "x" if c.isalpha() else c for c in word),
         "upper": word.isupper(), "title": word.istitle(), "year": bool(YEAR.fullmatch(word)),
         "digit": word.isdigit(), "script": script}
    for offset in (-2, -1, 1, 2):
        f.update(local(i + offset, f"{offset}:"))
    return f


class CRF:
    def fit(self, records):
        import sklearn_crfsuite
        self.model = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1,
                                         max_iterations=120, all_possible_transitions=True)
        sequences = [bio(r) for r in records]
        self.model.fit([[features(t, i) for i in range(len(t))] for t, _ in sequences],
                       [tags for _, tags in sequences])
        return self

    def predict(self, texts):
        ts = [tokenize(t) for t in texts]
        tags = self.model.predict([[features(t, i) for i in range(len(t))] for t in ts])
        return [decode(t, y) for t, y in zip(ts, tags)]

    def predict_with_confidence(self, texts):
        """Attach the geometric mean of predicted BIO tag marginals to each span."""
        results = []
        for text in texts:
            tokens = tokenize(text)
            if not tokens:
                results.append([])
                continue
            sequence = [features(tokens, i) for i in range(len(tokens))]
            tags = self.model.predict_single(sequence)
            marginals = self.model.predict_marginals_single(sequence)
            spans = decode(tokens, tags)
            for span in spans:
                probabilities = [
                    marginals[i].get(tags[i], 0.0)
                    for i, (_, start, end) in enumerate(tokens)
                    if start >= span["start"] and end <= span["end"]
                ]
                span["confidence"] = round(math.exp(
                    sum(math.log(max(p, 1e-12)) for p in probabilities) / len(probabilities)
                ), 4)
            results.append(spans)
        return results


class Rules:
    """Longest non-overlapping training lexicon matches plus a year pattern."""
    def fit(self, records):
        counts = {}
        for record in records:
            for span in record["spans"]:
                phrase = tuple(norm(t[0]) for t in tokenize(record["text"][span["start"]:span["end"]]))
                if phrase:
                    counts.setdefault(phrase, Counter())[span["label"]] += 1
        self.lexicon = {phrase: c.most_common(1)[0][0] for phrase, c in counts.items()}
        self.max_len = max(map(len, self.lexicon), default=0)
        return self

    def predict(self, texts):
        result = []
        for text in texts:
            tokens = tokenize(text)
            words = [norm(t[0]) for t in tokens]
            spans = []
            i = 0
            while i < len(tokens):
                match = None
                for n in range(min(self.max_len, len(tokens)-i), 0, -1):
                    label = self.lexicon.get(tuple(words[i:i+n]))
                    if label:
                        match = (n, label)
                        break
                if match is None and YEAR.fullmatch(tokens[i][0]):
                    match = (1, "YEAR")
                if match:
                    n, label = match
                    spans.append({"start": tokens[i][1], "end": tokens[i+n-1][2], "label": label})
                    i += n
                else:
                    i += 1
            result.append(spans)
        return result
