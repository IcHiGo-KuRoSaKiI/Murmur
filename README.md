# Murmur

A tiny GPT that learns to write, right in your browser, while you watch.

[Open the live app](https://murmur-liard-nine.vercel.app)

![Murmur in the middle of training, with the loss chart falling](docs/murmur.png)

Most transformer explainers begin after the training is over. I wanted to show the training itself, so I built this. You pick a text or paste your own, and a small GPT starts from random numbers and learns it one character at a time, on your device, phones included. You can turn the knobs while it's learning, talk to it, and look inside its head.

It's deliberately small. It picks up the spelling, the rhythm and a few phrases of one text, and that's about it.

## what you can do with it

Watch the loss fall next to the random-guess line. A film strip keeps the old samples, so on *Alice in Wonderland* you see it go from `”uW”F‘(h“srhvgk,Vu’M` to `“Biste to on’t know what I hank her to Caterpillas;`.

Turn the learning rate up until it breaks. Batch size and gradient clipping are live too, and a change lands in about 25 to 40 ms, even in the middle of training.

Give it a start and let it carry on, with temperature, top-k and the next-character odds on screen.

Then look inside: attention for every layer and head, a map of the character embeddings, and a switch for each head that shows what the model loses without it. "How it actually works" plays 11 short animated screens with the weights you just trained.

## run it

```sh
npm ci
npm run dev
```

`npm test` runs the engine tests, and `npm run build` typechecks and writes `dist/`.

## what's real

| Part | Status |
|---|---|
| Architecture | **Real.** GPT-2 style: token and position embeddings, pre-LayerNorm blocks with causal multi-head attention and a GELU MLP, and an output layer tied to the embeddings |
| Training | **Real.** Every layer has its own forward and backward pass in TypeScript, with AdamW and gradient clipping. There's no ML library in here |
| Size | **Tiny.** About 60k to 470k weights, picked by timing your device |
| Tokens | **Simplified.** One character is one token |
| Data | **Simplified.** One text, split 90/10 |

Your text and the model stay on your device. If you let it remember the model, it's saved in your browser for 24 hours, and one tap clears it.

## numbers from my laptop

| Size | Weights | Speed |
|---|---|---|
| Small | about 61k | about 80 steps a second |
| Medium | about 108k | about 27 steps a second |
| Large | about 466k | about 4 steps a second |

On Shakespeare's sonnets the medium one gets under a validation loss of 2.2 by about step 500, which is roughly 20 seconds. The gradients are checked in Float64 on all 16 parameter groups, with a relative error around 1e-10.

## how it stays quick

It trains in a Web Worker on the CPU. The matrix multiplies run in WebAssembly SIMD, and there's a plain JavaScript fallback that's about 3 times slower.

Attention was eating more than half of every step at first, so I rewrote it as separate matrix multiplies for each head. And one long step would make every knob feel broken, so training is cut into pieces of about 40 ms and the worker answers the page between them.

## where things are

| Path | What's in it |
|---|---|
| `src/engine/` | The model, the trainer, the WebAssembly part and the worker |
| `src/ui/` | Everything you see |
| `public/corpora/` | The preset texts |
| `scripts/build-corpora.py` | Downloads and cleans the books, and writes the code sample |
| `tests/` | Gradient checks, training, attention, saving and loading |

## credits and licence

[MIT](LICENSE). The engine is a TypeScript port of `train_gpt2.c` from [llm.c](https://github.com/karpathy/llm.c) by Andrej Karpathy, also MIT. The books are public-domain texts from Project Gutenberg. The fonts are Newsreader and IBM Plex Mono, both under the SIL Open Font License. The notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
