import json
import sys
from pathlib import Path

import regex


GPT2_PATTERN = regex.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"
)


def build_gpt2_byte_encoder():
    byte_values = (
        list(range(33, 127))
        + list(range(161, 173))
        + list(range(174, 256))
    )
    codepoints = byte_values.copy()
    existing_bytes = set(byte_values)
    next_codepoint = 256
    for byte in range(256):
        if byte not in existing_bytes:
            byte_values.append(byte)
            codepoints.append(next_codepoint)
            next_codepoint += 1
    return {
        byte: chr(codepoint)
        for byte, codepoint in zip(byte_values, codepoints)
    }


GPT2_BYTE_ENCODER = build_gpt2_byte_encoder()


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


def load_gpt2_vocabulary(vocab_directory):
    vocab_directory = Path(vocab_directory)
    with open(vocab_directory / "vocab.json") as f:
        vocabulary = json.load(f)

    merge_ranks = {}
    with open(vocab_directory / "merges.txt") as f:
        header_pending = True
        rank = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if header_pending and line.startswith("#version:"):
                header_pending = False
                continue
            header_pending = False
            left, right = line.split(" ")
            merge_ranks[(left, right)] = rank
            rank += 1
    return vocabulary, merge_ranks


def encode_with_vocabulary(text, vocabulary, merge_ranks):
    ids = []
    for chunk in GPT2_PATTERN.findall(text):
        symbols = [GPT2_BYTE_ENCODER[byte] for byte in chunk.encode("utf-8")]
        while len(symbols) > 1:
            available_pairs = [
                pair for pair in zip(symbols, symbols[1:]) if pair in merge_ranks
            ]
            if not available_pairs:
                break
            best_pair = min(available_pairs, key=merge_ranks.__getitem__)

            merged_symbols = []
            index = 0
            while index < len(symbols):
                if (
                    index + 1 < len(symbols)
                    and (symbols[index], symbols[index + 1]) == best_pair
                ):
                    merged_symbols.append(symbols[index] + symbols[index + 1])
                    index += 2
                else:
                    merged_symbols.append(symbols[index])
                    index += 1
            symbols = merged_symbols
        ids.extend(vocabulary[symbol] for symbol in symbols)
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
        options = sys.argv[3:]
        if options[:1] == ["--vocab"] and len(options) == 2:
            vocabulary, merge_ranks = load_gpt2_vocabulary(options[1])
            print(
                json.dumps(
                    encode_with_vocabulary(
                        text.decode("utf-8"), vocabulary, merge_ranks
                    )
                )
            )
        elif options[:1] == ["--merges"] and len(options) in (2, 4):
            with open(options[1]) as f:
                merges = json.load(f)
            pretokenize_options = options[2:]
            if not pretokenize_options:
                print(json.dumps(encode_ids(list(text), merges)))
            elif pretokenize_options == ["--pretokenize", "gpt2"]:
                print(json.dumps(encode_gpt2(text.decode("utf-8"), merges)))
            else:
                raise RuntimeError(f"Unknown encode options {pretokenize_options}")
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
