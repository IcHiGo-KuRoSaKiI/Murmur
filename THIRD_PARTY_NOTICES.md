# Third-party notices

## llm.c

Murmur's training engine (`src/engine/kernels.ts`, `src/engine/model.ts`) is a
TypeScript port of `train_gpt2.c` from [karpathy/llm.c](https://github.com/karpathy/llm.c),
adapted to character-level training in the browser.

```
MIT License

Copyright (c) 2024 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Fonts

`public/fonts/` contains Newsreader and IBM Plex Mono, both under the SIL Open
Font License 1.1. Their licences are next to them:
`public/fonts/LICENSE-newsreader.txt` and `public/fonts/LICENSE-ibm-plex-mono.txt`.

## Texts

`sonnets.txt`, `alice.txt`, `pride-prejudice.txt` and `grimms.txt` in
`public/corpora/` are cleaned copies of public-domain books from
[Project Gutenberg](https://www.gutenberg.org/), with the Project Gutenberg
header, footer and trademark removed. *Pride and Prejudice* and *Grimms' Fairy
Tales* are excerpts of about 250 KB. The source address of each one is in
`public/corpora/index.json`. `code.txt` was written for Murmur and is MIT.
