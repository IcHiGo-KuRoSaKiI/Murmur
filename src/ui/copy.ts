/** Every explanation on the page: short sentences, first person, no hype. */

export const COPY = {
  hero: {
    title: 'A tiny GPT that learns to write, right here, while you watch.',
    lede: 'Pick a text. A real transformer trains from scratch on your device — phone included — and you can turn the knobs while it does. Then talk to it and look inside its head.',
    honest: ['real GPT-2 architecture', 'real gradients', 'trained on your CPU', 'tiny: ~60k–470k weights', 'one character at a time'],
  },
  pick: {
    lede: 'The model only ever sees the text you give it. Nothing is pre-trained. Shorter, more repetitive texts look like something sooner.',
    own: 'Paste anything: a chapter, your notes, song lyrics, a log file. Around 20,000 characters is enough for a fun run; more is better.',
    device: 'Before building, I time a few training steps of each size on your device and pick the biggest one that still feels live. You can override me.',
    sizes: {
      S: 'Small: 2 layers, 48 wide, sees 32 characters. About 61k weights. Runs on any phone.',
      M: 'Medium: 2 layers, 64 wide, sees 64 characters. About 108k weights. A mid-range phone keeps up.',
      L: 'Large: 4 layers, 96 wide, sees 128 characters. About 466k weights. Laptops; slow on phones.',
    },
  },
  tokens: {
    lede: 'A neural network only does arithmetic. So the first job is to turn letters into numbers, and the last job is to turn numbers back into letters.',
    body: [
      'This model is character-level: every distinct character in your text gets one id. That is the whole vocabulary. Big models like GPT-4 use word pieces instead (“ing”, “ tion”), roughly 100,000 of them. Same idea, bigger list.',
      'The model never sees the letter “e”. It sees id 32, looks up row 32 of a table of numbers (its embedding), and works with that. When it predicts, it produces one number per id, and I pick a letter from those.',
    ],
  },
  learn: {
    lede: 'Training is one loop: show it a chunk of text, ask it to guess each next character, measure how wrong it was, nudge every weight a little in the direction that would have made it less wrong. Repeat thousands of times.',
    loss: [
      'The loss is that “how wrong”, in nats per character. Lower is better. It is the average surprise the model feels at each real next character.',
      'A model that guesses uniformly at random scores ln(vocabulary size) — about 4.1 for 60 letters. That is the dashed line. Around 2.0 it has learned the common words and the shape of a sentence. Around 1.5 it has the style: this author’s rhythm, punctuation, names.',
      'Train loss is on the text it studies. Validation loss is on 10% it never studies. When val stops falling while train keeps falling, it is memorising instead of learning.',
    ],
    knobs: [
      'Learning rate is the size of each nudge. Too small and it crawls. Too big and it overshoots: the loss spikes, sometimes it never recovers. Try it. Gradient clipping caps the size of a nudge, so a bad step hurts less.',
      'Batch size is how many chunks it looks at before one nudge. Bigger batches give a steadier estimate of the right direction, but each step takes longer.',
    ],
    tape: 'Every few dozen steps I ask the model to write 120 characters from nothing, with a fixed random seed. This is the same question asked over and over, as it learns. Scrub through it.',
  },
  how: {
    lede: 'The chart shows that it learns. This chapter shows how: one character going through the model, step by step, and then one nudge of the weights — all read from the model on your device.',
    body: [
      'I built this because “it’s a neural network” explains nothing. Eleven screens, one idea each. Press Play, or step through with Next; drag the slider to scrub any screen. Every number is live: pick a different character, layer or head and the screens redraw.',
      'The first seven screens follow one character forward: a neuron, the letter table, self-attention taken slowly (compare, share, blend, four heads), and the whole block with its residual stream, ending in a probability for the next character.',
      'The last four are the learning: surprise as a number, the gradient flowing backwards, the actual weights before and after one nudge, and the same sentence measured again. That is the loop you watched on the chart, seen once, from the inside.',
    ],
    honest: 'What’s real: every vector, score, share, activation, probability and gradient here comes from the weights training above (or a copy of them for the learning screens). The learning screens use a plain SGD step much bigger than the training loop’s own so the change is visible; the loop itself uses AdamW with a step of 0.001 on random batches. When no model exists yet, a tiny stand-in with made-up weights runs the same arithmetic and says so.',
  },
  talk: {
    lede: 'Generation is prediction on repeat: feed the prompt, take the distribution over the next character, pick one, append it, feed it back in.',
    temperature: 'Temperature scales the scores before they become probabilities. Low (0.2) always takes the favourite: safe, repetitive. High (1.5) flattens the odds: surprising, then nonsense. 0.8 is a good middle.',
    topk: 'Top-k throws away everything except the k most likely characters before sampling. 0 means keep them all.',
    probs: 'These bars are the model’s actual next-character odds after what you typed. Type and watch them move. Leave it training and watch them sharpen.',
  },
  inside: {
    attention: [
      'Attention is how a position looks back at earlier positions and decides which ones matter. Each head learns its own habit. One often watches the previous character; another finds the start of the word; another hunts for the same letter earlier in the line.',
      'Tap a character to see where it looks. Thicker arcs mean more weight. Only the past is visible: a GPT cannot look ahead.',
    ],
    embeddings: [
      'An embedding is the list of numbers the model keeps for each character — its idea of what that character is. Nobody tells it that a, e, i, o, u belong together. If they end up near each other, it worked that out from the text.',
      'The model’s list has 48 to 96 numbers per character. I squash that to two with PCA (the two directions that keep the most spread) so it can be drawn. The percentages say how much of the spread survived the squash.',
    ],
    surgery: [
      'Switch a head off and its output is zeroed, in the forward pass and the backward pass. Then I re-measure the validation loss on the same fixed batch, so the difference is the cost of that head.',
      'Some heads barely matter. Some carry the whole show. While a head is off the model keeps training without it, so turn it back on before you leave.',
    ],
  },
  real: [
    { tag: 'real', title: 'Architecture', body: 'A GPT-2-style transformer: token and position embeddings, pre-norm blocks of causal multi-head attention and a GELU MLP, final layer norm, a weight-tied output layer. It is a TypeScript port of Andrej Karpathy’s llm.c (train_gpt2.c).' },
    { tag: 'real', title: 'Training', body: 'Real forward and backward passes, real gradients, AdamW with weight decay, gradient clipping. Every weight starts random on your device. Nothing is downloaded.' },
    { tag: 'tiny', title: 'Scale', body: 'Tens to hundreds of thousands of weights. GPT-2 had 124 million; today’s models have hundreds of billions. This one sees 32 to 128 characters at a time and runs on one CPU core in a Web Worker.' },
    { tag: 'simplified', title: 'Tokenizer', body: 'One id per character instead of word pieces. It makes the vocabulary small enough to learn in minutes, and makes the “letters become numbers” step visible.' },
    { tag: 'simplified', title: 'Data', body: 'A single text of 100–250k characters, split 90/10. Real models train on trillions of tokens for weeks. Expect this one to learn spelling, rhythm and a few phrases — not meaning.' },
  ],
  credits: {
    engine: 'llm.c by Andrej Karpathy (MIT) is the reference the engine was ported from.',
    fonts: 'Type: Newsreader (Production Type, OFL) for words, IBM Plex Mono (IBM, OFL) for the machine.',
    author: 'Built by Vedansh Kumar, who designs and builds LLM, RAG and agent systems. Whiff, the previous project, runs a real fruit-fly brain in the browser.',
  },
};
