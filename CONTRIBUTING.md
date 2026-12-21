# Contributing Guidelines

## Signals and Systems Project

### Coding Standards

- Use Python 3.
- Use only the Python standard library and `numpy` in `assignment.py`.
- Keep all exact required function names and parameter lists from the official project PDF.
- Include a short plain-English comment directly above every function.
- Keep all final implementations integrated inside `assignment.py` with no duplicate definitions.

### Branching and Pull Requests

| Member | Branch | Scope |
|---|---|---|
| Person 1 | `feature/question-1` | Question 1 |
| Person 2 | `feature/question-2` | Question 2 |
| Person 3 | `feature/question-3` | Question 3 |
| Person 4 | `feature/question-4` | Question 4 |
| Person 5 | `feature/questions-5-6-7` | Questions 5, 6, and 7 |

### Verification Before Merging

Run both commands and confirm zero errors:

```bash
python assignment.py
python -m unittest discover -s tests -v
```
