import json
import sys

import regex


GPT2_PATTERN = regex.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"
)


def find_top_pair(ids):
    pair_counts = {}
    for pair in zip(ids, ids[1:]):
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    return max(pair_counts, key=pair_counts.get)


def merge_pair(ids, pair, new_id):
    merged_ids = []
    index = 0
    while index < len(ids):
        if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
            merged_ids.append(new_id)
            index += 2
        else:
            merged_ids.append(ids[index])
            index += 1
    return merged_ids


def encode_ids(ids, merges):
    while True:
        for rank, merge in enumerate(merges):
            pair = tuple(merge)
            if any(
                (ids[index], ids[index + 1]) == pair
                for index in range(len(ids) - 1)
            ):
                ids = merge_pair(ids, pair, 256 + rank)
                break
        else:
            return ids


def encode_gpt2(text, merges):
    ids = []
    for chunk in GPT2_PATTERN.findall(text):
        chunk_ids = list(chunk.encode("utf-8"))
        ids.extend(encode_ids(chunk_ids, merges))
    return ids


def decode_ids(ids, merges):
    vocabulary = [bytes([byte]) for byte in range(256)]
    for left, right in merges:
        vocabulary.append(vocabulary[left] + vocabulary[right])
    data = b"".join(vocabulary[token_id] for token_id in ids)
    return data.decode("utf-8", errors="replace")


def main():
    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    # TODO: Uncomment the code below to pass the first stage
    #
    command = sys.argv[1]
    if command == "bytes":
        with open(sys.argv[2], "rb") as f:
            data = f.read()
        print(json.dumps(list(data)))
    elif command == "top-pair":
        with open(sys.argv[2]) as f:
            ids = json.load(f)
        print(json.dumps(find_top_pair(ids)))
    elif command == "merge":
        with open(sys.argv[2]) as f:
            ids = json.load(f)
        pair = tuple(map(int, sys.argv[4].split(",")))
        print(json.dumps(merge_pair(ids, pair, 256)))
    elif command == "train":
        with open(sys.argv[2], "rb") as f:
            ids = list(f.read())
        num_merges = int(sys.argv[4])
        merges = []
        for index in range(num_merges):
            pair = find_top_pair(ids)
            merges.append(pair)
            ids = merge_pair(ids, pair, 256 + index)
        print(json.dumps(merges))
    elif command == "encode":
        with open(sys.argv[2], "rb") as f:
            text = f.read()
        with open(sys.argv[4]) as f:
            merges = json.load(f)
        options = sys.argv[5:]
        if not options:
            print(json.dumps(encode_ids(list(text), merges)))
        elif options == ["--pretokenize", "gpt2"]:
            print(json.dumps(encode_gpt2(text.decode("utf-8"), merges)))
        else:
            raise RuntimeError(f"Unknown encode options {options}")
    elif command == "decode":
        with open(sys.argv[2]) as f:
            ids = json.load(f)
        with open(sys.argv[4]) as f:
            merges = json.load(f)
        print(json.dumps(decode_ids(ids, merges)))
    else:
        raise RuntimeError(f"Unknown command {command}")


if __name__ == "__main__":
    main()
