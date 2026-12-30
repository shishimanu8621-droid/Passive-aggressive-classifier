# TODO — FakeNewsDetection (GitHub-ready)

## Steps
1. [x] Python se Hugging Face dataset "davanstrien/WELFake" download karo. Kuch rows padh kar confirm karo ki kaunsa label FAKE hai (andaza mat lagao).
2. [x] Duplicates aur khali rows hatao. Logistic Regression, Naive Bayes, SGD compare karo, best save karo. Accuracy aur confusion matrix nikalo.
3. [x] UI sundar aur mobile-friendly banao: dark mode, confidence score, example buttons, history, model accuracy section.
4. [x] Har feature test karo.
5. [x] README.md, requirements.txt, .gitignore banao. Dataset GitHub par nahi jayega. README mein dataset credit aur limitations likho.
6. [x] Live Fact Check via FreeLLMAPI (/v1/search + /v1/chat/completions). API key .env mein, .env .gitignore mein. Test "Virat Kohli is dead" -> FALSE.

## Status
- Step 1: completed — WELFake downloaded, label 0='fake', label 1='real' confirmed from ClassLabel, saved to wel_fake.csv (72,134 rows)
- Step 2: completed — SGD Classifier best (96.59% acc), LR 94.73%, NB 85.80%; model.pkl, vectorizer.pkl, confusion_matrix.png saved
- Step 3: completed — dark mode mobile UI with confidence, example buttons, history, accuracy section
- Step 4: completed — all endpoints tested (/ , /predict, /history, DELETE /history)
- Step 5: completed
- Step 6: completed — /fact-check returns verdict, reason, sources, writing_style; tested claim "Virat Kohli is dead" -> FALSE