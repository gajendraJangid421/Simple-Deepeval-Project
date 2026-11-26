from bot import chunks, to_vector, tokenize, cosine, chunk_vectors

q = to_vector(tokenize("How long do we have to quarantine a flaky test?"))
for c, v in zip(chunks, chunk_vectors):
    s = cosine(q, v)
    if s > 0:
        print(round(s, 3), c[:50])