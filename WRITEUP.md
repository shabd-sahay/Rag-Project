# What failed and why

<!-- OUTLINE: replace each section's notes with your own sentences. Keep the whole thing to one page. -->

## 1. Setup
- 5 corpora × 100 documents; library grown from 20 to 100.
- Top 5 chunks → Qwen2.5 7B answers → keyword scoring (correct?) + Llama 3.1 8B judge (supported?).

## 2. Failure: the search confused similar documents
- **What:** Annual reports, Hit@1 at 100 documents: 87.5% → 72.5% as the library grew.
- **Why:** 55 of 100 reports come from companies that appear more than once. 7 of the 11 misses were the same company in a different year.
- **Fix:** add the document title to every chunk. Hit@1 went from 72.5% to 92.5%.

## 3. Failure: two-document questions found only one document
- **What:** both documents found for 54 of 100 questions.
- **Why:** the whole question was searched at once, so one part took all 5 chunks.
- **Fix:** search each part separately. Now 100 of 100.

## 4. Failure: right document, wrong answer
- **What:** after the fixes, only 108 of 200 one-document answers are correct, and annual reports are worst at 8 of 40.
- **Why:** annual reports need calculations from tables, and the answer key is often rounded while the scoring needs exact numbers. In research papers, the chunks held the answer text for only 32% of questions.

## 5. Failure: the fixes didn't reduce hallucination
- **What:** without annual reports, 8 → 9 of 160 (one-document) and 4 → 6 of 80 (two-document).
- **Why:** the fixes changed the search, not the answer model. Fewer "not in documents" replies meant more attempts, and so more chances to add unsupported things.

## 6. Failure: the measurement itself is imperfect
- The judge is right 82% of the time on text answers and 61% on numbers, so annual reports aren't used for hallucination conclusions.
- The keyword rules were too strict in some cases: 36 of the 40 wrong answers outside annual reports were judged supported.
- Hand check: *[your agreement with the judge, out of 50]*

## 7. What I'd do next
- Ask questions that don't name their document, like real users do.
- Read tables properly, and let the model do calculations with a tool.
- Use a stronger judge.
