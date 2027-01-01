# Terminal pane: threat note

The pane (`console/terminal.py`, `console/static/terminal.js`) runs the user's own Claude Code, Codex or Antigravity CLI inside the
Ratchet window. Whoever controls that terminal can run commands as the user, so it matters who can open one. Reviewed on 2026-12-21, on Windows
and, for the tests, on Linux; "What was reviewed" says how.

## Who could attack, and what stops them

| Attacker | What stops them |
|---|---|
| A web site open in the user's browser | The WebSocket needs exactly one `Origin` that equals the console's own address, and a one-time token that only the page in the Ratchet window can ask for. A missing `Origin` is refused too. |
| A site that points its own name at 127.0.0.1 (DNS rebinding) | `Host` must be `localhost` or `127.0.0.1` with the console's port. |
| Another computer on the network | The console listens on 127.0.0.1. The terminal also checks the caller's address and the address it is bound to, so it stays off if the console is ever bound to more. |
| Someone who sees or repeats a request | A token works once, for 30 seconds. It travels in a WebSocket header, not in the URL, and is not logged. |
| Another page shown in the Ratchet window | The window hands out a token only while it shows the console's address. |
| A page that sends its own command | The page names one of three programs. The server finds the program itself, in absolute folders of the user's PATH, never in the current folder. |
| Pasted text with hidden control characters | The pane removes them before the text reaches the program. Programs cannot write to the clipboard through the terminal. |

**Browser mode.** `ratchet.py` makes a new 32-byte key at each start and gives it to the console over a pipe, only when it shows the
console in its own window. Without that key the server refuses every session, whatever the page does.
The `RATCHET_WINDOW` variable alone enables nothing: it only tells the console to read the key from the pipe.

**End of a session.** It ends when the page closes, reloads or leaves, when the program ends, when `ratchet.py` ends, and when the
console is killed. Windows: a job object kills every process of the session. Linux: a guard process collects and kills them. A program
gets 2 seconds to end by itself.

**What is stored.** Nothing typed or shown is written down, and Ratchet never reads or stores a login. "Connect Ratchet's tools" writes
only inside Ratchet's data folder: `.terminal/claude-mcp.json` for Claude Code, `.agents/mcp_config.json` for Antigravity. Codex gets a
command line option. No global config is changed.

`tests/test_terminal.py` checks the refusals, the end of a session and the log.

## What was reviewed

| Point | Result |
|---|---|
| Script injection in the console page | Every place that puts text into the page was read, and then hostile text was put into the values the console sends for its demo part, a few at a time, in a real browser. Fixed: files from a part's `export/` folder were served as pages and scripts at the console's own address, and are downloads now; a few values from `setup.json`, `status.json` and the results came out as markup on the part page, and are escaped now. The policy is sent with every response. |
| The door | Twelve requests at once with one token: one is let in, eleven get 403. A client that is let in and stays silent is dropped after 10 s. No route hands out a token or the key. |
| The window | Tried in the real window: the console's page gets a token, a page from another address gets nothing, and the console's page gets one again afterwards. |
| Starting the program | Only absolute folders are searched. Arguments that `cmd.exe` could misread are refused. Config files are written only inside Ratchet's data folder. |
| End of a session | No process was left in any run. A session ends in under 0.1 s. It took 2 s when the program was printing, because nobody read its output while it closed; fixed. At the close of the window, session and servers are gone after 0.07 s. The window's own process takes about 2 s more, and an empty pywebview window takes as long. One close of 15.8 s, measured earlier on a PC short of memory, did not come back, and its cause is not known. |
| The MCP server and other web pages | A page from another address is refused by the MCP server and by every route that changes something. It cannot read an answer or the event stream. |

## What is left

1. **Script injection in the console page.** A script that runs in the page inside the window can ask for a token, start a program and type
   into it. The barrier is the console's content security policy (own scripts only, inline ones by hash), so any loosening of it, and any
   new route that serves a file from a part, needs a review.
2. **Other programs of the same user.** They can already run commands as that user. They can also read this process's memory, and so the key.
3. **The AI program itself.** It has the user's rights and its own permission prompts. A part file or a web page it reads can try to
   mislead it. Ratchet does not sandbox it.
4. **The AI's rights on a part are no lock.** "Ask first" and "Pause" bind an AI that works through Ratchet's tools. An AI program with
   a shell, or any other program of the user, can get past them. Tried: it can open the event stream, read the page key and approve its
   own change, and the history then says that the user clicked. It can save a setup through the console without any key, and the history
   says that the user did it. It can write `setup.json` itself, and the history says "edited outside Ratchet". It can also rewrite the
   history. A stronger check on the approval alone would close none of the other ways.
5. **The environment.** The program gets the user's normal environment, including an API key if the user set one there, as in any terminal.
6. **Tools without a password.** Ratchet's MCP server on 127.0.0.1 has no token of its own, so every program on this PC can use its tools.
   That was so before this pane. Web pages are kept out by the Host and Origin check.
7. **The event stream can be opened, not read, by a web page** that knows a part's name. While it is open, Ratchet believes that the
   part's page is open.
8. **Sign-in browser.** If the program opens the browser and none was running, that browser may belong to the session and close with it.
   This is reasoned, not tested.
9. **Linux.** The tests pass there (`tests/test_terminal.py`), and on 2026-12-22 the pane was used in the real window (Ubuntu 24.04, X11, a stand-in program and a shell; Wayland was not tried). WebKitGTK holds pywebview to the page's content policy, so pywebview is given plain code instead (`desktop.keep_page_policy`); the policy, the token, the Origin check and the 127.0.0.1 binding are unchanged. A process that gets root (`sudo`, setuid) can outlive the guard, because the guard may not kill it.
10. **macOS.** Not tested. It has no subreaper, so a program that detaches itself may outlive the session.
11. **Real programs.** The tests use a harmless stand-in. No AI program was started and no sign-in was tried.
12. **The Ratchet Studio page.** It became the start page after this review. Its tests try hostile text in the AI's reason and in the
    card of a CAD script (`tests/test_studio_page.py`, `tests/test_studio_edit.py`). The check of every place that puts text into the
    page was not repeated on it.
