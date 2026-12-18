# Evaluation protocol

The retrieval rules were written before any results were produced. The answer rules and the
multi-document rules were written after the retrieval results and a small prompt test on practice
questions, but before any test question was answered.

## Retrieval

1. **What is a hit?** At least one of the top k chunks comes from the correct document for that question. It checks the search, not the answer.
2. **Which k?** I report Hit@1, Hit@3 and Hit@5. My main number is Hit@5 because the model reads 5 chunks, so anything outside them is never seen.
3. **Which questions?** I use the same 40 questions per corpus at every scale (20 to 100 documents), because then any drop in score comes from the added documents, not from different questions.
4. **What are the train questions for?** Only for practice: choosing settings such as chunk size and prompt. They are never in the final results.
5. **Known weakness:** a chunk can come from the correct document but not contain the answer, so hit-rate can look too good.

## Answers: is it correct?

Decided by comparing keywords, with no model involved.

1. Both answers are made lowercase. Punctuation and small words ("the", "of") are removed.
2. **Numbers must match exactly, with no rounding.** Only the format is ignored: `$3,625.6` equals `3625.6`, and `five` equals `5`. If the correct answer is 1.5, then 1.49 is wrong.
3. At least half of the other keywords of the correct answer must appear in the model's answer.
4. Yes/no answers must match exactly.
5. If a question has several accepted answers, matching any one is enough.
6. **Known weakness:** correct answers in the financial data are often rounded, so a right calculation can be marked wrong. Keywords can also miss a right answer written in different words.

## Answers: is it supported?

1. **Faithful:** the 5 chunks support everything in the answer.
2. **Hallucination:** the model answered, but the chunks do not support it.
3. **Abstained:** it replied `NOT IN DOCUMENTS`. This is not correct, but it is not a hallucination. It is counted separately.
4. **Who decides?** A judge model, because an answer can be correct without being supported by the chunks. I check 40 to 50 answers by hand and report how often I agree with the judge.

## Multi-document questions

1. Each one joins two of the 40 fixed questions, from two different documents. There are 20 per corpus, and each fixed question is used once.
2. Both documents are among the first 20, so every question can be answered at every scale.
3. They are reported separately and never mixed with the single-document scores.
4. **Hit:** both documents are in the top 5 chunks. I also report how often only one was found.
5. **Correct:** both parts are correct.
6. **Known weakness:** these are two-part questions, not true comparisons between documents.

## Before and after the search fixes

These rules were written after the first results, to measure two fixes fairly.

1. **Fix 1:** the document's title is added to every chunk before making its vector.
2. **Fix 2:** a two-part question is searched one part at a time: 3 chunks for part 1 and 2 for part 2.
3. Everything else stays the same: documents, questions, chunks, number of chunks, models and prompt.
4. The setup was chosen by comparing 8 options on the practice questions. Searching each part separately had also been tried once on the test questions before that, so its test result is not a fully independent check.
5. **Answer text found:** for every evidence passage of a question, at least half of its 5-word sequences appear in the top 5 chunks. Questions without an evidence passage are left out. This is stricter than a hit, because it checks the passage and not only the document. It is approximate.
6. **Known weakness:** the system finds the two parts because the question says "Part 1" and "Part 2". Real users do not write like that.

## The judge

1. The judge is `llama3.1:8b`. It is not Qwen, because a model tends to be too kind to its own answers.
2. Its instructions were improved on practice questions. The first version got 69 of 120 decisions right and often answered the question itself. The final version got 97 of 120 on the same cases.
3. The final version was then tested on a new random draw of practice questions and wrong answers: 89 of 120 right (74%). It was right on 62 of 76 text answers (82%) but only 27 of 44 number answers (61%).
4. So the judge's decisions on financial numbers are not reliable and are not used for conclusions. It also misses some wrong answers, so the real hallucination rate may be higher.
5. If the judge gives no clear decision, the answer is counted as "not judged".

## The hand check

These rules were written before any answer was checked by hand.

1. I check 50 answers from the improved system with 100 documents. They are picked at random: 7 single and 3 two-document answers per corpus. Answers that only say `NOT IN DOCUMENTS` are left out, because there is nothing to judge.
2. The decisions of the judge and of the keyword scoring are not shown in the sheet.
3. First I decide if the 5 chunks support the answer. Only then do I see the correct answer and decide if the answer is correct.
4. Correct means the same meaning, even in different words. If only rounding differs, I mark that separately. It still counts as wrong in the main results.
5. If I am not sure, I say so. These answers are counted separately.
6. I report how often I agree with the judge and with the keyword scoring, for text and for financial answers separately.
7. **Known weakness:** 50 answers checked by one person give only a rough number.
