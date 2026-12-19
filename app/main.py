import json
import sys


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
        pair_counts = {}
        for pair in zip(ids, ids[1:]):
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
        top_pair = max(pair_counts, key=pair_counts.get)
        print(json.dumps(top_pair))
    elif command == "merge":
        with open(sys.argv[2]) as f:
            ids = json.load(f)
        pair = tuple(map(int, sys.argv[4].split(",")))
        merged_ids = []
        index = 0
        while index < len(ids):
            if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                merged_ids.append(256)
                index += 2
            else:
                merged_ids.append(ids[index])
                index += 1
        print(json.dumps(merged_ids))
    else:
        raise RuntimeError(f"Unknown command {command}")


if __name__ == "__main__":
    main()
