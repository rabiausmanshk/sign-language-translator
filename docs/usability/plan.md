# Usability test plan (Kainat)

## Goal
Find out whether first-time users can understand what the translator is doing, fix mistakes, and get a sentence spoken,
without help from us.

## Participants
5 users who have not seen the project (fellow students, mix of familiar / not familiar with sign language).
At least one person uses the keyboard only for one task, and one person uses the page on a phone.

## Setup
- Laptop with webcam, Chrome or Edge, server running (`uvicorn app.main:app`), sound on.
- One observer takes notes, one facilitator reads the tasks. No hints unless the user is stuck for more than 2 minutes.
- Think-aloud: "Please say what you are thinking while you use it."

## Tasks
| # | Task (read to the user) | Success means |
|---|---|---|
| 1 | "Tell the computer that you want water." | The sentence "I want water" (or similar) appears and the user notices it. |
| 2 | "The computer added a wrong word. Remove only that word." | User presses Undo (or U) and not Clear. |
| 3 | "Make the computer say your sentence out loud, then save it." | User presses Speak, then Finish; the sentence appears in History. |
| Extra | "The app is not sure about a sign. What is it asking you?" | User reads the amber "Not sure. Did you mean ...?" message correctly. |

## What we observe and record (per user, per task)
- Task success (yes / with help / no) and time in seconds.
- Number of errors (wrong button, confusion about state).
- Whether the user noticed the status message and the confidence bar.
- Comments said aloud (quote them).
- After all tasks: the SUS questionnaire (`sus_questionnaire.md`) and 2 open questions:
  "What was the most confusing part?" and "What would you change first?"

## Analysis
- Success rate and mean time per task.
- SUS score per user and average (above 68 = above average usability).
- List every problem, rate it 1 (cosmetic) to 4 (blocks the task), and fix the 3 worst ones first.

## Ethics
Tell users we test the website, not them. No video of faces is saved; only notes. They can stop at any time.
