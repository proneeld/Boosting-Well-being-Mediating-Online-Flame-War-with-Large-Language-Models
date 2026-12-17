import argparse
import hashlib
import json
import re
import sys
import unittest
import zipfile
from collections import Counter
from pathlib import Path

MISSING = {"", "nan", "none", "null", "[deleted]", "[removed]"}
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_text(value):
    # Keep language/Markdown intact: sarcasm, negation and quotes matter to the LLM.
    if value is None or not isinstance(value, str):
        return None
    value = CONTROL_CHARS.sub(" ", value.replace("\r\n", "\n").replace("\r", "\n")).strip()
    return value if value.casefold() not in MISSING else None


def clean_speaker(value):
    value = clean_text(value)
    return value if value else None


def clean_score(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and int(value) == value:
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value)
    return None


def subtree_signature(node):
    # Only use this to identify *exact* repeated sibling subtrees.
    raw = json.dumps(node, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).digest()


def transform_post(data, source_name):
    # Convert a nested post to a flat, reply-linked representation.
    if not isinstance(data, dict):
        raise ValueError("Post JSON is not an object")
    source_name = source_name.removesuffix(".json").replace("\\", "/").strip("/")
    post_id = source_name
    category = source_name.split("/", 1)[0].rsplit("-", 1)[0]
    title = clean_text(data.get("Post_Title"))
    post_text = clean_text(data.get("post_text ", data.get("post_text")))
    roots = data.get("Threads", [])
    if not isinstance(roots, list):
        raise ValueError("Threads must be a list")

    # A DFS keeps the original hierarchy even if text or a username was deleted.
    # The source-index-based comment IDs do not change when siblings are removed.
    flat = []
    removed_sibling_duplicates = 0
    omitted_empty_leaves = 0
    stack = [(roots, None, "t", 1)]
    while stack:
        siblings, parent_id, prefix, depth = stack.pop()
        seen_subtrees = set()
        accepted = []
        for index, node in enumerate(siblings):
            if not isinstance(node, dict):
                continue
            signature = subtree_signature(node)
            if signature in seen_subtrees:
                removed_sibling_duplicates += 1
                continue
            seen_subtrees.add(signature)
            accepted.append((index, node))

        # Reverse before stacking so DFS preserves the original Reddit order.
        for index, node in reversed(accepted):
            child_path = f"{prefix}{index}" if prefix == "t" else f"{prefix}.{index}"
            comment_id = f"{post_id}:{child_path}"
            children = node.get("Replies", [])
            if not isinstance(children, list):
                children = []
            text = clean_text(node.get("Reply_Text"))
            if text is None and not children:
                omitted_empty_leaves += 1
                continue
            flat.append({
                "id": comment_id,
                "parent_id": parent_id,
                "speaker": clean_speaker(node.get("From")),
                "text": text,
                "timestamp": clean_text(node.get("Timestamp")),
                "score": clean_score(node.get("Reply_Score")),
                "depth": depth,
            })
            if children:
                stack.append((children, comment_id, child_path, depth + 1))

    return {
        "post_id": post_id,
        "source_file": source_name + ".json",
        "category": category,
        "title": title,
        "post_text": post_text,
        "comments": flat,
    }, removed_sibling_duplicates, omitted_empty_leaves


def zip_posts(zip_path):
    # Yield (post_record, duplicate_siblings, missing_leaves) without extracting files.
    seen_post_hashes = set()
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = sorted(name for name in archive.namelist()
                         if name.lower().endswith(".json")
                         and not name.startswith("__MACOSX/")
                         and not name.startswith("./__MACOSX/"))
        if not members:
            raise ValueError("The ZIP contains no JSON posts")
        for name in members:
            try:
                data = json.loads(archive.read(name).decode("utf-8-sig"))
                source = name.lstrip("./")
                post, duplicates, missing = transform_post(data, source)
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                print(f"Skipping invalid source {name}: {exc}", file=sys.stderr)
                continue

            # Only eliminate identical *entire* posts, not different comments
            # that happen to use the same wording or have the same post title.
            signature_data = {
                "title": post["title"], "post_text": post["post_text"],
                "comments": [
                    (c["speaker"], c["text"], c["timestamp"], c["score"],
                     c["parent_id"].split(":", 1)[-1] if c["parent_id"] else None)
                    for c in post["comments"]
                ],
            }
            hash_value = hashlib.sha256(json.dumps(signature_data, sort_keys=True,
                                                    ensure_ascii=False).encode()).digest()
            if hash_value in seen_post_hashes:
                print(f"Skipping exact duplicate post {name}", file=sys.stderr)
                continue
            seen_post_hashes.add(hash_value)
            yield post, duplicates, missing


def run_pipeline(source, output=None, dry_run=False):
    stats = Counter()
    categories = Counter()
    out_stream = None
    try:
        if not dry_run:
            if not output:
                raise ValueError("Specify --output unless using --dry-run")
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            out_stream = open(output, "w", encoding="utf-8", newline="\n")
        for post, duplicate_count, missing_count in zip_posts(source):
            stats["posts"] += 1
            stats["comments"] += len(post["comments"])
            stats["missing_comment_text"] += sum(c["text"] is None for c in post["comments"])
            stats["missing_speaker"] += sum(c["speaker"] is None for c in post["comments"])
            stats["duplicate_sibling_subtrees"] += duplicate_count
            stats["omitted_empty_leaves"] += missing_count
            categories[post["category"]] += 1
            if out_stream:
                out_stream.write(json.dumps(post, ensure_ascii=False) + "\n")
    finally:
        if out_stream:
            out_stream.close()
    print("Part A preprocessing summary" + (" (dry run: no file written)" if dry_run else ""))
    for key in ("posts", "comments", "missing_comment_text", "missing_speaker",
                "duplicate_sibling_subtrees", "omitted_empty_leaves"):
        print(f"  {key}: {stats[key]}")
    print("  posts by category:", dict(sorted(categories.items())))
    if not dry_run:
        print(f"Cleaned JSONL saved to: {output}")
    return stats


class PreprocessingTests(unittest.TestCase):
    def test_clean_missing_fields(self):
        self.assertIsNone(clean_text("  nan  "))
        self.assertIsNone(clean_text("[removed]"))
        self.assertIsNone(clean_speaker("[deleted]"))
        self.assertEqual(clean_text("Don't stop!"), "Don't stop!")
        self.assertEqual(clean_score("-5"), -5)

    def test_retains_reply_tree_and_deduplicates_siblings(self):
        reply = {"Reply_Text": "I disagree", "From": "Alice", "Timestamp": "t1",
                 "Reply_Score": 1, "Replies": [{"Reply_Text": "No", "From": "Bob",
                                                    "Timestamp": "t2", "Replies": []}]}
        raw = {"Post_Title": "An example", "post_text ": "nan", "Threads": [reply, reply]}
        post, duplicates, missing = transform_post(raw, "Example-2/post.json")
        self.assertEqual(duplicates, 1)
        self.assertEqual(missing, 0)
        self.assertEqual(len(post["comments"]), 2)
        self.assertEqual(post["comments"][0]["id"], "Example-2/post:t0")
        self.assertEqual(post["comments"][1]["parent_id"], "Example-2/post:t0")
        self.assertEqual(post["comments"][1]["id"], "Example-2/post:t0.0")
        self.assertIsNone(post["comments"][0]["parent_id"])

    def test_deleted_parent_still_connects_child(self):
        raw = {"Post_Title": "Title", "Threads": [
            {"Reply_Text": "[removed]", "From": "[deleted]", "Replies": [
                {"Reply_Text": "Reply", "From": "Valid", "Replies": []}]}]}
        post, _, _ = transform_post(raw, "Game-47/example.json")
        self.assertEqual(len(post["comments"]), 2)
        self.assertIsNone(post["comments"][0]["text"])
        self.assertIsNone(post["comments"][0]["speaker"])
        self.assertEqual(post["comments"][1]["parent_id"], post["comments"][0]["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="Dataset_v2.zip", help="Instructor's ZIP archive")
    parser.add_argument("--output", default="cleaned_reddit.jsonl", help="Cleaned output (when run normally)")
    parser.add_argument("--dry-run", action="store_true", help="Inspect without writing data")
    parser.add_argument("--self-test", action="store_true", help="Run in-memory validation tests")
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(PreprocessingTests)
        success = unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
        return 0 if success else 1
    try:
        run_pipeline(args.input, args.output, args.dry_run)
    except (OSError, zipfile.BadZipFile, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
