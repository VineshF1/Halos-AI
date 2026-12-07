"""
sql_agent.py — command-line access to the Text-to-SQL pipeline.

The pipeline itself lives in sql_pipeline.py, which the API also uses, so there
is one implementation to test and evaluate.

Usage:
    python sql_agent.py "Who won the 2023 Monaco Grand Prix?"
    python sql_agent.py --interactive
"""

from __future__ import annotations

import argparse

from sql_pipeline import answer_question


def interactive_loop() -> None:
    print("Halos F1 SQL agent — type 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in ("exit", "quit", "q"):
            return
        if question:
            print("\n" + answer_question(question).answer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask natural-language questions about the F1 database")
    parser.add_argument("question", nargs="?", help="natural-language question")
    parser.add_argument("--interactive", "-i", action="store_true", help="start an interactive REPL")
    parser.add_argument("--show-sql", action="store_true", help="print the generated SQL")
    args = parser.parse_args()

    if args.interactive:
        interactive_loop()
    elif args.question:
        result = answer_question(args.question)
        if args.show_sql and result.sql:
            print(result.sql)
        print(result.answer)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
