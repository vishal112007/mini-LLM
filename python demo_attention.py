import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)  # same random numbers every run

# ---------------------------------------------------------
# 1. DATA: sentences -> words -> numbers
# ---------------------------------------------------------
corpus = [
    "hello friends how are you",
    "the tea is very hot",
    "india won the cricket match",
    "i like to drink tea",
    "the festival is very big",
    "my name is vishal",
    "how are you my friend",
    "the match is very good",
    "i like sweets and tea",
    "hello my name is vishal",
]

# <END> is the stop sign after every sentence
text = " <END> ".join(corpus) + " <END>"
words = text.split()

vocab = sorted(set(words))  # the model's dictionary
vocab_size = len(vocab)

word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for w, i in word_to_idx.items()}

data = torch.tensor([word_to_idx[w] for w in words])

print("Vocabulary size:", vocab_size)
print("Total words:", len(data))

# ---------------------------------------------------------
# 2. SETTINGS
# ---------------------------------------------------------
block_size = 6       # how many words the model looks at
batch_size = 16      # how many examples at once
embed_dim = 16       # numbers on each word card
steps = 2000         # practice balls in the net
learning_rate = 0.01


# ---------------------------------------------------------
# 3. BATCHES: x = input words, y = correct next words
# ---------------------------------------------------------
def get_batch():
    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x, y


# ---------------------------------------------------------
# 4. MODEL: word card + position card + attention + marks
# ---------------------------------------------------------
embedding = nn.Embedding(vocab_size, embed_dim)      # word card
pos_embedding = nn.Embedding(block_size, embed_dim)  # position card
head = nn.Linear(embed_dim, vocab_size)              # marks for every word


def forward(x):
    T = x.shape[1]
    # who + where
    e = embedding(x) + pos_embedding(torch.arange(T))
    # attention: each word listens to earlier words only
    w = torch.tril(torch.ones(T, T))
    w = w / w.sum(dim=1, keepdim=True)
    # own card + mix of earlier cards, then give marks
    return head(e + w @ e)


# ---------------------------------------------------------
# 5. TRAINING: guess -> loss -> fix -> repeat
# ---------------------------------------------------------
params = (
    list(embedding.parameters())
    + list(pos_embedding.parameters())
    + list(head.parameters())
)
optimizer = torch.optim.AdamW(params, lr=learning_rate)

for step in range(steps):
    x, y = get_batch()
    scores = forward(x)
    loss = F.cross_entropy(scores.view(-1, vocab_size), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        print("step", step, "loss", round(loss.item(), 4))


# ---------------------------------------------------------
# 6. GENERATE: write one word at a time
# ---------------------------------------------------------
def generate(start_word, n_words):
    idx = torch.tensor([[word_to_idx[start_word]]])
    with torch.no_grad():
        for _ in range(n_words):
            scores = forward(idx[:, -block_size:])
            nxt = scores[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
    return " ".join(idx_to_word[i] for i in idx[0].tolist())


print()
print(generate("hello", 12))
print(generate("my", 12))
print(generate("the", 12))
