# GUI notes (Kainat): where each usability heuristic appears

Page: `app/static/index.html`. Data: WebSocket `/ws` (contracts 1 and 2), commands back with contract 3.

| Heuristic (Nielsen) | Where it is on our page |
|---|---|
| 1. Visibility of system status | The `#status` box and the header pills always say what is happening: connecting, connected, waiting for the camera, "Got it", "Not sure", or "Connection lost. Reconnecting in N s". The confidence bar and percentage show how sure the model is. |
| 2. Match with the real world | Signs are shown as everyday words ("thank you", "me (I)") instead of code labels, and the sentence is shown as normal English with capitals and punctuation. |
| 3. User control and freedom | Undo removes the last word, Clear empties the sentence, Finish saves it to History, and Start/Stop camera gives the user control of the webcam at any time. |
| 4. Consistency and standards | Every card has the same layout (icon, title, badge on the right); green always means "OK", amber always means "not sure", red always means a problem; buttons look and behave the same everywhere. |
| 5. Error prevention | Low-confidence signs (< 60%) are not added to the sentence. Clear needs a second press within 3 seconds, so one accidental press does not delete everything. Speak, Copy and Finish are disabled while the sentence is empty. |
| 6. Recognition rather than recall | "Likely next signs" shows suggestion buttons, the signs already used are shown as chips under the sentence, and the help section lists all 20 signs, so the user does not have to remember them. |
| 7. Flexibility and efficiency | Keyboard shortcuts (S speak, U undo, X clear, F finish, V camera) for experts, which can be switched off; optional "speak automatically on Finish"; a 🔊 button on each history item to repeat an old sentence. |
| 8. Aesthetic and minimalist design | Only five cards: camera, detected sign, sentence, history, how it works. Extra information (all signs, shortcuts) is folded away in a details section. |
| 9. Help users recover from errors | "Not sure. Did you mean drink or water? Please sign it again, a bit slower." uses `top3`. When the camera or server fails, the page says so and tells the user what to try. |
| 10. Help and documentation | "How it works" shows the 3 steps; the details section lists the 20 signs and the shortcuts; a camera tip explains framing and light. |

## Accessibility (WCAG 2.1 AA)
- Colours chosen for AA contrast in light and dark mode (`@media (prefers-color-scheme: dark)`).
- State is never shown by colour alone: icons (✓ ? ⚠), words, and a striped bar for "not sure".
- `aria-live="polite"` on the sentence; `role="status"` on the status box; a hidden assertive announcer for button results.
- `role="progressbar"` with `aria-valuenow` on the confidence bar; alt text on the camera image.
- All controls are real `<button>`s, at least 44 px tall, with a visible yellow focus outline; a "Skip to the sentence" link.
- Responsive: one column under 860 px, with the camera, sign and sentence first; no sideways scrolling at 390 px; usable at 200% zoom.
- Respects `prefers-reduced-motion`.

## Computer Graphics part
`/video` streams MJPEG from `app/main.py`: each webcam frame goes through MediaPipe Holistic, the pose and both hand
skeletons are drawn on the frame with OpenCV (`drawing_utils`), the picture is mirrored, and "Show your hands" is drawn
when no hand is found. With no webcam it streams a "No camera found" picture instead of failing.
