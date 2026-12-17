# Evaluation protocol

These rules were written before any results were produced.

## Retrieval

1. **What is a hit?** At least one of the top k chunks comes from the correct document for that question. It checks the search, not the answer.
2. **Which k?** I report Hit@1, Hit@3 and Hit@5. My main number is Hit@5 because the model reads 5 chunks, so anything outside them is never seen.
3. **Which questions?** I use the same 40 questions per corpus at every scale (20 to 100 documents), because then any drop in score comes from the added documents, not from different questions.
4. **What are the train questions for?** Only for practice: choosing settings such as chunk size and prompt. They are never in the final results.
5. **Known weakness:** a chunk can come from the correct document but not contain the answer, so hit-rate can look too good.
