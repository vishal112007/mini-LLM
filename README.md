# Mini LLM (built from scratch in PyTorch)

A tiny language model that learns from a small text and writes new words one at a time. I built it to understand how GPT-style models work.

## What it does
Give it one word ("hello"). It guesses the next word, adds it, and repeats until it reaches the end tag.

##architecture diagram of your mini LLM
<img width="1266" height="898" alt="image" src="https://github.com/user-attachments/assets/8f992855-b24b-4446-bd36-86d7734f514b" />

## What I built
- Turned words into numbers (vocabulary, tokens, tensors)
- Made training batches (x = input, y = correct next word)
- Word embedding + position embedding
- A layer that gives a score to every word in the vocabulary
- Training loop with loss, backward pass and optimizer
- Text generation, one word at a time

## Results
Loss goes down while training:

| Step | Loss |
|------|------|
| 100  | 0.157 |
| 200  | 0.034 |
| 300  | 0.013 |
| 400  | 0.007 |

Generated text from the input "hello":

```
hello friends how are you <END> the tea is very hot <END>
```


## How to run
```
pip install torch
python demo.py
python demo.py             # version 1: no attention
python demo_attention.py   # version 2: with simple attention
```

## Limitations (honest note)
- The training text is only 2 sentences, so the model mostly memorises them.
- It has no attention layer yet, so it is not a full GPT.
- Words are split by spaces, with no real tokenizer.

## Next steps
- Add a self-attention layer
- Train on a bigger text file
- Use a proper tokenizer
- Save and load the trained model

## What I learned
How tokens, embeddings, loss and training work together in a language model.
