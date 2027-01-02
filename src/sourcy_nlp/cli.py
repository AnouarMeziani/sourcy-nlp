import argparse
import json
from pathlib import Path
from .core import fields, read_jsonl, redact
from .experiment import run
from .models import CRF, Rules


def main():
    parser = argparse.ArgumentParser(description="SOURCY request information extraction")
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("data", help="Annotated JSONL")
    ev.add_argument("--output", default=None)
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--learning-curve", action="store_true")
    pr = sub.add_parser("predict")
    pr.add_argument("data", help="Training JSONL")
    pr.add_argument("text")
    pr.add_argument("--model", choices=["crf", "rules"], default="crf")
    pr.add_argument("--confidence", action="store_true", help="Include CRF span scores")
    err = sub.add_parser("errors")
    err.add_argument("data")
    err.add_argument("--output", required=True, help="Local JSONL with test titles and errors")
    err.add_argument("--model", choices=["crf", "rules"], default="crf")
    err.add_argument("--seed", type=int, default=42)
    pack = sub.add_parser("review-pack")
    pack.add_argument("data")
    pack.add_argument("output")
    pack.add_argument("--count", type=int, default=40)
    pack.add_argument("--seed", type=int, default=17)
    agree = sub.add_parser("agreement")
    agree.add_argument("data")
    agree.add_argument("review")
    agree.add_argument("--reviewed-ids", help="JSON array of completed IDs from the annotation editor")
    merge = sub.add_parser("merge-review")
    merge.add_argument("data")
    merge.add_argument("review")
    merge.add_argument("--reviewed-ids", required=True)
    merge.add_argument("--output", required=True)
    repeat = sub.add_parser("repeat")
    repeat.add_argument("data")
    repeat.add_argument("--seeds", default="42,43,44,45,46,47,48,49,50,51")
    repeat.add_argument("--output", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("csv")
    prep.add_argument("output")
    prep.add_argument("--limit", type=int, default=120)
    prep.add_argument("--seed", type=int, default=42)
    tr = sub.add_parser("transformer")
    tr.add_argument("data")
    tr.add_argument("--model", choices=["dziribert", "xlmr"], required=True)
    tr.add_argument("--output", required=True, help="Local checkpoint directory")
    tr.add_argument("--report", required=True, help="Aggregate JSON metrics")
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "prepare":
        from .prepare import prepare
        print(f"Prepared {prepare(args.csv, args.output, args.limit, args.seed)} private records")
        return
    records = read_jsonl(args.data)
    if args.command == "review-pack":
        from .core import write_jsonl
        from .review import review_pack
        write_jsonl(args.output, review_pack(records, args.count, args.seed))
        print(f"Wrote {args.count} blank review records")
        return
    if args.command == "merge-review":
        from .review import merge_review
        from .core import write_jsonl
        ids = set(json.loads(Path(args.reviewed_ids).read_text()))
        merged = merge_review(records, read_jsonl(args.review), ids)
        write_jsonl(args.output, merged)
        print(f"Merged {len(ids)} reviewed records; remaining labels are provisional")
        return
    if args.command == "agreement":
        from .review import agreement
        ids = set(json.loads(Path(args.reviewed_ids).read_text())) if args.reviewed_ids else None
        print(json.dumps(agreement(records, read_jsonl(args.review), ids), indent=2))
        return
    if args.command == "repeat":
        from .repeated import repeated_evaluation
        result = repeated_evaluation(records, [int(s) for s in args.seeds.split(",")])
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))
        return
    if args.command == "errors":
        from .analysis import inspect
        rows = inspect(records, args.seed, args.model)
        Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"Wrote {len(rows)} local test records")
        return
    if args.command == "transformer":
        from .transformer import train_transformer
        result = train_transformer(records, args.model, args.output, args.epochs,
                                   args.batch_size, args.seed, args.device)
        Path(args.report).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["test"]["micro"], indent=2))
        return
    if args.command == "evaluate":
        result = run(records, args.seed, args.learning_curve)
        out = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output:
            Path(args.output).write_text(out + "\n", encoding="utf-8")
        print(out)
    else:
        text = redact(args.text)
        model = (CRF if args.model == "crf" else Rules)().fit(records)
        if args.confidence and args.model != "crf":
            parser.error("--confidence requires --model crf")
        spans = (model.predict_with_confidence([text]) if args.confidence else model.predict([text]))[0]
        print(json.dumps({"text": text, "fields": fields(text, spans), "spans": spans},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
