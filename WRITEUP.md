# What failed and why

**Setup.** 5 corpora of 100 documents each (research papers, book summaries, Wikipedia, annual reports,
and a mix), with the library grown from 20 to 100 documents. The same 40 questions per corpus are asked at
every size, plus 20 two-document questions. The top 5 chunks go to Qwen2.5 7B, which answers. Correctness is
checked with keyword rules, and support with a Llama 3.1 8B judge.

## 1. The search confused similar documents
**What:** for annual reports, the right document came first for 87.5% of questions with 20 documents, but
only 72.5% with 100.
**Why:** 55 of the 100 reports come from companies that appear more than once. 7 of the 11 misses picked the
same company's report from a different year. The chunks don't say which report they come from, so
"revenue in 2012" looks the same in every year's report.
**Fix:** add the document's title to every chunk before making its vector. This raised it to 92.5%.

## 2. Two-document questions found only one document
**What:** both documents were in the top 5 for only 54 of 100 questions.
**Why:** the whole question was searched at once, so the part that matched best took all 5 chunks.
**Fix:** search each part on its own (3 chunks for part 1, 2 for part 2). Now 100 of 100. Correct answers
rose from 12 to 28 of 100.

## 3. Right document, wrong answer
**What:** even after the fixes, only 108 of 200 one-document answers are correct (97 before).
**Why:** finding the right document isn't the same as finding the right passage. In research papers, the
answer text was in the top 5 chunks for only 32% of questions, because papers are long. In annual reports
the answer text was there for 36 of 40 questions, yet only 6 of those 36 were answered correctly: the answers
need calculations from tables, which a 7B model often gets wrong. Another 5 were wrong only because the
answer key is rounded and my rules require exact numbers.

## 4. The fixes didn't reduce hallucination
**What:** leaving out annual reports, the judge found 8 → 9 hallucinations in 160 one-document answers, and
4 → 6 in 80 two-document answers.
**Why:** the fixes changed the search, not the answer model. With better chunks, Qwen said
"not in documents" less often (30 → 21 of 200) and tried to answer more, which also gave it more chances to
add unsupported details. Better search improves correctness, but it doesn't make the model more careful.

## 5. The measurement itself is imperfect
- **The judge:** on practice questions with known outcomes, it was right 82% of the time for text answers,
  but only 61% for numbers. So I don't draw hallucination conclusions for annual reports. Its first version
  often answered the question itself instead of checking the answer.
- **Faithful isn't correct:** outside annual reports, 36 of the 40 wrong answers were judged supported.
  Some repeat a true fact that doesn't answer the question; others are right but worded differently from
  the answer key.
- **Hand check:** I checked 50 random answers myself and agreed with the judge on **[__ of 50]** and with the
  keyword rules on **[__ of 50]**.
- **Easy questions:** every question names its document. Without the name, Hit@5 at 100 documents falls to
  45–92.5% (research papers are worst), so these results are an upper limit for real users.

## 6. What I'd do next
- Test questions that don't name their document, as real users write them.
- Keep tables as tables, and let the model do calculations with a calculator tool.
- Use a stronger judge, and report confidence intervals: 40 questions per corpus is a small sample.
