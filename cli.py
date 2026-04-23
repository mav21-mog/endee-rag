#!/usr/bin/env python3
"""
cli.py – Command-line interface for the Endee RAG system

Usage:
  python cli.py ingest  --file path/to/doc.txt
  python cli.py ingest  --text "Some raw text" --source my_note
  python cli.py ask     "What is Endee?"
  python cli.py stats
  python cli.py reset
"""

import argparse, json, sys, textwrap
from rag_engine import ask, ingest_text, ingest_file, index_stats, drop_index, ensure_index


def cmd_ingest(args):
    if args.file:
        n = ingest_file(args.file)
        print(f"✓ Ingested {n} chunks from '{args.file}'")
    elif args.text:
        n = ingest_text(args.text, source=args.source or "cli")
        print(f"✓ Ingested {n} chunks from source '{args.source or 'cli'}'")
    else:
        print("Error: provide --file or --text", file=sys.stderr)
        sys.exit(1)


def cmd_ask(args):
    query = " ".join(args.query)
    print(f"\n🔍 Query: {query}\n{'─'*60}")
    result = ask(query)
    print(f"\n💡 Answer:\n{result['answer']}")
    print(f"\n📚 Sources: {', '.join(result['sources']) or 'none'}")
    print(f"\n🧩 Top context chunks:")
    for i, ctx in enumerate(result["contexts"], 1):
        snippet = textwrap.shorten(ctx["text"], width=120, placeholder="…")
        print(f"  [{i}] score={ctx['score']}  source={ctx['source']}")
        print(f"       {snippet}")


def cmd_stats(args):
    s = index_stats()
    print(json.dumps(s, indent=2))


def cmd_reset(args):
    confirm = input("This will delete all ingested data. Type 'yes' to confirm: ")
    if confirm.strip().lower() == "yes":
        drop_index()
        ensure_index()
        print("✓ Index reset.")
    else:
        print("Aborted.")


def main():
    parser = argparse.ArgumentParser(
        description="Endee RAG – CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command")

    # ingest
    p_ingest = sub.add_parser("ingest", help="Add documents to the knowledge base")
    p_ingest.add_argument("--file", help="Path to .txt or .md file")
    p_ingest.add_argument("--text", help="Raw text string")
    p_ingest.add_argument("--source", default="cli", help="Source label")

    # ask
    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("query", nargs="+", help="Question")

    # stats
    sub.add_parser("stats", help="Show index statistics")

    # reset
    sub.add_parser("reset", help="Drop and recreate the index")

    args = parser.parse_args()
    dispatch = {"ingest": cmd_ingest, "ask": cmd_ask, "stats": cmd_stats, "reset": cmd_reset}

    if args.command not in dispatch:
        parser.print_help()
        sys.exit(1)

    dispatch[args.command](args)


if __name__ == "__main__":
    main()
