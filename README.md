# SwiftScreen

**A resume screener that ranks applicants for a job in seconds.** Type a job description or keywords, and SwiftScreen scores every resume in a ~9,500-row dataset from 0 to 10 and shows the strongest and weakest matches with their major, experience, GPA and skills.

Built with a team at **UCSB DataOrbit 2025** (datathon), as a Colab notebook with an interactive widget UI.

![SwiftScreen ranking resumes for a Machine Learning Engineer job description](docs/media/swiftscreen-demo.png)

*A local run of the scoring function (`predict_best_resumes`) on the bundled `resume_data.csv`, showing the top 8 distinct resumes for an ML engineer job description.*

## How it works

```mermaid
flowchart LR
  A[Kaggle resume dataset<br/>~9.5k rows] --> B[Clean + combine fields]
  B --> C[MiniLM sentence embeddings]
  B --> D[Feature extraction<br/>experience, GPA, major, skills]
  C --> E[Scoring]
  D --> E
  E --> F[Ranked top / bottom matches<br/>ipywidgets UI]
```

1. **Preprocessing.** Drops ID-like and date columns, fills gaps, and joins each resume's fields into one text block.
2. **Embeddings.** Encodes every resume with `all-MiniLM-L6-v2` (Sentence Transformers).
3. **Feature extraction.** Pulls years of experience and GPA (normalized to a 4.0 scale) from free text.
4. **Scoring.** Each factor is scored from 0 to 1, and the final 0 to 10 score is their weighted average:
   - **skill match:** the share of the job's keywords (filler words like "years" dropped) that closely match a word in the resume's skills (fuzzy ratio of 0.8 or more). Resumes that match under 20% of the keywords score 0.
   - **experience:** a boost that grows faster than linearly with years, capped at 5 years
   - **major:** full credit for relevant majors (CS, software engineering, data science, AI, IT)
   - **GPA:** a small bonus, normalized to a 4.0 scale
5. **UI.** An `ipywidgets` text box and button return the top and bottom matches inline.

## Tech Stack

Python, pandas, Sentence Transformers (MiniLM), PyTorch, scikit-learn, ipywidgets, Google Colab

## Run it

The easiest path is Google Colab:

1. Open `final_resume_screener_original_with_widget.ipynb` in Colab.
2. Upload `resume_data.csv` to your Google Drive (the notebook reads `/content/drive/MyDrive/resume_data.csv`), or change `file_path` to wherever you put it.
3. Run all cells, then type a query like `Python machine learning` into the widget.

`final_resume_screener.py` is a plain-Python export of the same notebook.

## Limitations and next steps

This was a time-boxed datathon build, and these are the honest gaps:

- **The neural scorer isn't trained yet.** `ResumeMatchModel` (a 3-layer PyTorch network over the embeddings) is defined, but the training loop wasn't finished, so it is left out of the score and ranking comes from the weighted rules above.
- **Rows repeat resumes.** The dataset pairs each resume with several job postings (~340 distinct resumes across ~9.5k rows), and the experience field comes from the posting's requirement rather than the candidate. The demo above collapses repeated resumes.
- **The query embedding isn't used.** Next step: rank by cosine similarity between the job description and resume embeddings, then fine-tune the scorer on labeled job/resume pairs (the dataset includes a `matched_score` column that could serve as labels).
- **Major filtering is keyword-based**, which favors technical roles.
- **Colab-only** because of `drive.mount`; a small Gradio or Streamlit app would make it runnable and hostable anywhere.

## Data

A public resume dataset from Kaggle (`resume_data.csv`, ~9.5k rows), included in this repo.
