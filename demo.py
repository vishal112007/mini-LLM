import torch
import torch.nn as nn
import torch.nn.functional as F

corpus=["hello friends how are you","the tea is very hot"]
text = " <END> ".join(corpus) + " <END>"
print(text)
words = text.split()
print(words)
vocab = sorted(set(words))#set removes the empty space
vocab_size = len(vocab)#
print(vocab)
print(vocab_size)
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for w, i in word_to_idx.items()}
print(word_to_idx)


"""tensor is the just a list odf number that pytorch ca use """

data = torch.tensor([word_to_idx[w] for w in words])
print(data)
print(len(data))

"""adding the transformer which can guess the upcoming words for the user quers"""
block_size = 3
batch_size = 4

def get_batch():
    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in starts])
    y = torch.stack([data[i+1:i+block_size+1] for i in starts])
    return x, y
"""
Model's guess = the student's answer
y = the answer key
Loss = marks the student lost
"""
x, y = get_batch()
print(x)
print(y)

#nn.embedding()converting the nuber with th suitable works
embedding = nn.Embedding(vocab_size, 8)
out = embedding(x)
print(out.shape)
#postion embedding give the position to embedding word
pos_embedding = nn.Embedding(block_size, 8)
positions = torch.arange(block_size)
pos = pos_embedding(positions)
print(pos.shape)
final = out + pos
print(final.shape)

# tranformer gusses the hightest possiblites for next outcomes
head = nn.Linear(8, vocab_size)
scores = head(final)
print(scores.shape)

#transformer choose the highest probability outcome
guess = scores.argmax(dim=-1)# picks the higest probablites outcomes
print(guess)
print(y)

#less probability

loss = F.cross_entropy(scores.view(-1, vocab_size), y.view(-1))
print(loss)

head = nn.Linear(8, vocab_size)
scores = head(final)
print(scores.shape)

guess = scores.argmax(dim=-1)
print(guess)
print(y)

loss = F.cross_entropy(scores.view(-1, vocab_size), y.view(-1))
print(loss)

#optimizer it test the models again and agin
params = list(embedding.parameters()) + list(pos_embedding.parameters()) + list(head.parameters())
optimizer = torch.optim.AdamW(params, lr=0.01)
for step in range(500):
    x, y = get_batch()
    out = embedding(x)
    final = out + pos_embedding(torch.arange(block_size))
    scores = head(final)
    loss = F.cross_entropy(scores.view(-1, vocab_size), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(step, loss.item())

#now the model using of his learning make whole correct sentence
idx = torch.tensor([[word_to_idx["hello"]]])
for _ in range(11):
    e = embedding(idx[:, -block_size:])
    p = pos_embedding(torch.arange(e.shape[1]))
    s = head(e + p)
    nxt = s[:, -1, :].argmax(dim=-1, keepdim=True)
    idx = torch.cat([idx, nxt], dim=1)
print(" ".join(idx_to_word[i] for i in idx[0].tolist()))        