# Tokenizer in Python

A small byte-pair encoding (BPE) tokenizer written from scratch in Python, in about 200 lines. It learns merge rules from a text file, encodes text into token IDs and decodes them back. It can split text into chunks the way GPT-2 does, and with GPT-2's own `vocab.json` and `merges.txt` it produces the same token IDs as GPT-2. Its only dependency is [`regex`](https://pypi.org/project/regex/), for the Unicode classes in GPT-2's splitting pattern.

It was built for the CodeCrafters [Build Your Own Tokenizer](https://codecrafters.io/challenges/tokenizer) challenge.

Here it learns three merges from `aaabdaaabac`, then encodes the text with them and decodes it back:

```console
$ printf 'aaabdaaabac' > text.txt
$ ./your_program.sh bytes text.txt
[97, 97, 97, 98, 100, 97, 97, 97, 98, 97, 99]
$ ./your_program.sh train text.txt --num-merges 3 > merges.json
$ cat merges.json
[[97, 97], [256, 97], [257, 98]]
$ ./your_program.sh encode text.txt --merges merges.json > ids.json
$ cat ids.json
[258, 100, 258, 97, 99]
$ ./your_program.sh decode ids.json --merges merges.json
"aaabdaaabac"
```

Merge `i` creates token `256 + i`. So `aa` became 256, `aaa` 257 and `aaab` 258, and 11 bytes became 5 tokens.

With GPT-2's vocabulary, the output matches GPT-2's real token IDs:

```console
$ printf "Hello world, it's 2026!" > hello.txt
$ ./your_program.sh encode hello.txt --vocab gpt2
[15496, 995, 11, 340, 338, 1160, 2075, 0]
```

## Commands

| Command | What it prints |
| --- | --- |
| `bytes text.txt` | The file's UTF-8 bytes as a JSON list |
| `top-pair ids.json` | The most frequent pair of neighbouring IDs. A tie goes to the pair that appears first |
| `merge ids.json --pair a,b` | The list with every `a, b` replaced by the new ID 256 |
| `train text.txt --num-merges n` | `n` merge rules learned from the file's bytes, as a JSON list of pairs |
| `encode text.txt --merges merges.json` | The text's token IDs, using merge rules from `train` |
| `encode text.txt --merges merges.json --pretokenize gpt2` | The same, but the text is first split into chunks with GPT-2's pattern |
| `encode text.txt --vocab dir` | GPT-2's token IDs, using `vocab.json` and `merges.txt` from `dir` |
| `decode ids.json --merges merges.json` | The text the IDs stand for, as a JSON string |

## Code layout

Everything is in [`app/main.py`](app/main.py):

| Function | What it does |
| --- | --- |
| `find_top_pair`, `merge_pair` | Count neighbouring pairs, and replace one pair with a new ID |
| `encode_ids` | Apply learned merge rules to a list of byte IDs |
| `encode_gpt2` | Split text with GPT-2's pattern, then encode each chunk on its own |
| `build_gpt2_byte_encoder` | GPT-2's table that maps each of the 256 bytes to a printable character |
| `load_gpt2_vocabulary`, `encode_with_vocabulary` | Read GPT-2's `vocab.json` and `merges.txt`, and encode with them |
| `decode_ids` | Rebuild each token's bytes from the merge rules and decode them as UTF-8 |
| `main` | Reads the command line, runs the command and prints JSON |

## How it works

**Training.** Training starts from the text's raw bytes, so every ID from 0 to 255 is already a token. It then repeats one step `--num-merges` times: find the most frequent neighbouring pair, give it the next free ID (256, 257, ...) and replace every copy of it, left to right. The pairs, in the order they were made, are the merge rules. Pair counts go into a dict, which keeps the order pairs were first seen, so `max` picks the earliest pair when counts tie.

**Encoding.** Encoding applies the same rules to new text. It looks for the earliest rule whose pair is in the list, applies it, and starts again. It stops when no rule's pair is left. Applying the rules in the order training made them gives the same tokens training would.

**Pretokenizing like GPT-2.** Without pretokenizing, a merge can join the end of one word to the start of the next. Here 8 merges learned from `the cat sat on the mat. the cat ate.` include `the c`, which crosses a space:

```console
$ ./your_program.sh encode cat.txt --merges merges.json
[261, 256]
$ ./your_program.sh encode cat.txt --merges merges.json --pretokenize gpt2
[258, 32, 99, 256]
```

With `--pretokenize gpt2`, the text `the cat` is first split into `the` and ` cat` with GPT-2's regular expression. That pattern keeps contractions like `'s` apart and keeps runs of letters, digits and punctuation in separate chunks. A leading space stays on the word after it. Each chunk is encoded on its own, so no token crosses a chunk boundary.

**Matching GPT-2.** GPT-2's files don't store merges as pairs of IDs. Each line of `merges.txt` is two strings, and `vocab.json` maps strings to IDs. To keep those files printable, GPT-2 maps every byte to a visible character: printable bytes map to themselves, and the rest (like the space) are moved to characters from 256 up. That's why a space shows up as `Ġ` in the files. The tokenizer rebuilds that byte table, turns each chunk into those characters, and keeps merging the pair with the lowest rank in `merges.txt` until none is left. Then it looks each resulting string up in `vocab.json`.

**Decoding.** Decoding needs no vocabulary file. Tokens 0–255 are single bytes, and token `256 + i` is the bytes of the two tokens in merge `i` joined together. So one pass over the merge rules gives every token's bytes. The bytes of all the IDs are joined first and decoded as UTF-8 after. A token can end partway through a character, like the first three bytes of 👋, so decoding each token on its own would break it. Bytes that still aren't valid UTF-8 become `�`.

## Limitations

- **Training doesn't pretokenize.** `train` learns from the whole file as one list of bytes, so its merges can cross word boundaries. Only `encode` has `--pretokenize`.
- **It's slow on large inputs.** Training recounts every pair after each merge. Encoding with `--merges` checks the rules one by one from the start after every merge. That's fine for the challenge's inputs, but not for training on a large corpus or encoding with tens of thousands of rules.
- **No special tokens.** Text like `<|endoftext|>` is encoded as ordinary text, not as GPT-2's token 50256.
- **No decoding with `--vocab`.** `decode` only takes merge rules from `train`, not GPT-2's files.
- **Errors aren't friendly.** A missing argument or an unknown command ends with a Python traceback.

## Running it

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.14 or newer. `your_program.sh` runs `app/main.py` through `uv`, which installs `regex` on first use.

```sh
./your_program.sh train text.txt --num-merges 10
```

`--vocab` needs a directory holding GPT-2's `vocab.json` and `merges.txt`. You can download them from [Hugging Face](https://huggingface.co/openai-community/gpt2/tree/main).

There's no local test suite. The tokenizer was tested against CodeCrafters' tester with `codecrafters submit`.
