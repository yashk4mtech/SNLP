"""Clinical Coreference Resolution - command line entry point.

  python main.py train                 train all models and save them to models/
  python main.py predict "<note>"      analyze a clinical note in the terminal
  python main.py evaluate              run all experiments (about 10 min on CPU)
  python main.py serve                 start the web app at http://localhost:8000
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("train")
    sub.add_parser("evaluate")
    p = sub.add_parser("predict")
    p.add_argument("text")
    p.add_argument("--tau", type=float, default=0.15, help="abstention threshold (0-1)")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.command == "evaluate":
        from src.experiments import run
        run()
        return

    from src.pipeline import ClinicalPipeline
    if args.command == "train":
        ClinicalPipeline.train().save()
        print("Models saved to models/")
    elif args.command == "predict":
        result = ClinicalPipeline.load_or_train().analyze(args.text, args.tau)
        print("\nMentions")
        for m in result["mentions"]:
            print(f"  {m['text']:<22} {m['type']:<10} {m['exp']}")
        print("\nStructured output")
        print(json.dumps(result["structured"], indent=2))
    elif args.command == "serve":
        from src.server import serve
        serve(ClinicalPipeline.load_or_train(), args.port)


if __name__ == "__main__":
    main()
