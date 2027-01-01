# Changelog

All notable changes to Ratchet are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.1] - 2027-01-01

### Fixed

- The list of parts says when a newer version is out, with a button to get it. In 1.0.0 only the **⋯** menu of an open part did.
- From source: a pixi older than 0.85 now says that it is too old. In 1.0.0 it stopped with "expected a string, found table". `pixi self-update` updates it.

## [1.0.0] - 2026-12-31

Everything is free and open source (GPL-3.0-or-later): the app, the solver and the mesher. `README.md` lists each analysis with its textbook error, `docs/analyses.md` its limits.

### New: the Ratchet Solver and the Ratchet Mesher

Ratchet now has its own solver (C++) and its own mesher (C++ and Python). Both are free and open source like the rest, and the installer brings them along.

- Ratchet uses them by itself. CalculiX and Gmsh stay: they take over what the two cannot do, and the report says which program made the numbers, and why.
- On 62 examples the Ratchet Solver was 7 to 500 times faster than CalculiX with Intel's PARDISO (solver time only, measured on 2026-12-24). A whole check also meshes, draws pictures and writes the report, so it gains less. The table is in [docs/reference.md](docs/reference.md#ratchet-solver-and-ratchet-mesher).
- **Graphics card, experimental and off at the start.** Settings, Use the graphics card. It is for very large models: vibration from 200,000 mesh points, large deflection from 300,000, buckling from 330,000, linear static from 830,000 and heat from 2.5 million. Smaller ones stay on the processor, which is faster there. It needs an OpenCL card with double precision and its driver. It was tested on one card only, an AMD Radeon RX 6700S on Windows. If the card fails, the processor solves the model, and the report says which one ran.
- From source, `pixi run native` builds both. Without it CalculiX and Gmsh do everything.
- To compare, switch them off with `RATCHET_EXTERNAL_SOLVER=off` and `RATCHET_EXTERNAL_MESHER=off`.

### Wrong in 0.1.0: check your old results

0.1.0 gave these results without an error. Run the part again if one fits your case. Sizes are from the small test case named in each line.

- **Bolt given a whole face instead of the ring under its head.** The bolt then pressed on all of the face (8 mm aluminium plate, 836 mm² face): 36 MPa, safety factor 6.7, Pass. Right: 198 MPa, 1.21, a Fail at the needed 1.5. Every bolt set up this way is hit, also one in a slot or on the wall of a tube. 1.0 finds the ring in the same setup: run it again.
- **Contact or bolt on a part whose loaded face turns** (two 200 x 10 x 5 mm beams, end turns 2.7 degrees). Bolted: force in the joint 2822 N, now 878 N (3.2 times too high). Deflection 5.17 mm, now 6.37 mm (19 % too small). Peak stress 212 MPa, now 238 MPa (11 % too low). Contact only: a false 312 MPa at the free end, now 6.9 MPa; the true peak is 239 MPa, so the reported peak was 31 % too high.
- **Contact between curved faces.** The flat triangles left small gaps. Cylinder pressed on a flat (Hertz): surface pressure 38 % too low and von Mises stress below it 41 % too low. Now within 1.3 %.
- **Pressure on a box of a face.** It acted only on the mesh triangles that lay wholly inside. 2 MPa on 110 mm² gave 171 N instead of 220 N (22 % too low), and 200 N on a finer mesh. A pressure on whole faces was right. Run it again.
- **Force or remote load on a narrow box**, narrower than about two mesh elements. The total was right, its middle was not: on a 4 mm box with 5 mm elements the deflection came out 7 % too small and passed. Now 1.4 %. Run it again, with elements smaller than the box.
- **Force on a hole with a coarse mesh.** Elements that would fold over at the hole get straight edges, and those parts of the hole wall were left out of the load. The total was right, its place was not: a pin load on two ears went unevenly into them, deflection 0.216 mm instead of 0.188 mm (15 % too large). Now 0.188 mm on the same mesh. Supports on a hole were hit the same way. Run it again if the two meshes gave different answers.
- **Bore held radially (`cyl`) with something else on its rim**: a remote load, a pin, a bolt head or a second support. These were read in the wrong directions. Thin sleeve under torque: 9 to 11 % off, shown as converged. Now 0.1 %. Run it again.
- **Narrow edge that touches a wide face with smaller elements.** Bonded, it was held at a few points only: deflection 0.709 mm instead of 0.752 mm. In contact (2 mm edge, 3 mm elements): 6 to 9 % off, or no result. Run it again.
- **Press fit smaller than the mesh can follow.** The straight element edges took up the overlap: 20 mm shaft, 0.02 mm, 4 mm elements gave 1 MPa on the coarse mesh and 79 MPa on the fine one, right is 405 MPa. Now 392 and 397 MPa. A small clearance is closed by the same edges; 1.0 says so and asks for smaller elements.
- **Thin part in a stack, with elements larger than it is thick.** Its contact faces gave way too much: five shims of 1 mm were pressed together 6.0 % too far. Now 1.4 %. Run it again if the movement matters.
- **One face in contact with two others**, such as a shaft in two bushes. The force of the first joint was wrong (-487 instead of +486 N) and so was every bolt or pin check made from it. Stresses and the safety factor were right.
- **Support that carries a load on its own face through a remote coupling or a rigid pin.** Its force left that load out: 500 N instead of 900 N. Only checks made from the support force are hit, such as bolts and welds. Run them again.
- **Buckling under outside pressure.** The solver keeps the direction of the pressure, the real one follows the wall. For a long tube or ring the factor reads up to a third too high. That is still so in 1.0, which says it beside the factor and gives no Pass below 4/3 of the factor you need.
- **Fatigue with three or more load cases.** The pair with the widest swing was judged, not the worst one. States of 0, -200 and +190 MPa: factor 2.0 instead of 1.4. Two load cases were right. Run it again.
- **Fatigue of a twisted part that is also pressed a little.** The mean stress was left out as soon as the compression was slightly larger than the tension. 6061-T6, a load that goes on and off, 100 MPa of torsion with 10 MPa of compression: factor 1.11 instead of 0.86. Run it again.
- **Vibration or Buckling ticked beside the main check, on a part with changed sizes.** The extra run took the sizes written in the part's script, not yours. A plate set to 8 mm: the main check solved 8 mm (0.297 kg), the vibration run 5 mm (0.185 kg). Run it again.
- **Load cases (steps).** The results showed the last case, not the worst. On a beam with two cases: deflection 0.0001 mm instead of 6.37 mm, peak stress 73 MPa instead of 239 MPa, and a check that passes showed as failed. The safety factor was right.
- **Finer elements on a long face.** A size set on a long face was not kept all along it: on a rounding 160 mm long, 0.43 mm was asked and the elements were 0.6 to 1.0 mm, so the peak stress there could read too low. Now they have the size you set along the whole face.
- **Misspelled material key.** It was ignored. `{"name": "6061-T6", "yield": 100}` passed with safety factor 5.0 on the library yield; with 100 MPa it is about 1.8. Now the run is refused and names the key.
- **Bonded faces with a gap.** Faces 1 mm apart were not tied at all, and the run passed with a warning in the log only. Now the run is refused and names the distance.
- **Manufacturing check.** A round bar passed as sheet metal and as a flat cut part. Now it fails.
- **Buckling of tube frames.** A member without axial load showed a meaningless factor (up to 10^18). A portal frame that sways was 9 % too low (155 instead of 171).
- **Buckling with a fast CalculiX you built yourself, when the memory ran out.** The run ended as if it had worked, and all factors could show as 1.0 (right: 370 to 472). Run it again. Build the solver again first, see below.
- **Library materials.** 4130 yield is 435 MPa, was 460 MPa (old safety factor 6 % too high); its tensile strength is 670 MPa, was 560 MPa. Poisson's ratio changed for ABS, HDPE, acrylic and the printed PLA, PETG, ABS and PA-CF.

### Added

- **Optimize** in the Setup list: Make it lighter searches the sizes, Topology optimization cuts material away.
- An AI or a program of your own can run Ratchet without a window or a browser, over stdio, and gets the stress pictures as PNG files.
- Open BREP (FreeCAD, CadQuery), STPZ and a zip that holds one CAD file, besides STEP and IGES. Open or drop several files at once. A file that is called like a part you have can update that part or become a new part with the same supports and loads. Drop a file on a part's page to give it a new shape or add it beside the part. From CAD updates a part that is here already. The part menu lists what changed last.
- **Split an assembly into its parts.** After a run, each part can become a part of its own that carries the forces its joints, contacts and bolts put on it, for every load case. Optimize it alone. Right-click a part, or ask your agent (`split_assembly`). The forces stay as the assembly found them: check a part that got much softer or stiffer in the assembly again.
- **Stress along a line.** Probe, Along line: click two points and read the curve between them, with a CSV file.
- **Compare.** Both sides have colours when Deflection was chosen: they show the stress, the older side was plain before.
- **Probes and pictures.** A probed value stays with the part, and all of them copy as a table and stand in the report. Where the safety factor is above 10 a probe says so, it read 10.00 before. A saved or copied picture now has the colour scale, the labels, the part name and the verdict.
- **Report as one file.** "Save report" gives one HTML file with the pictures, the setup and the numbers. It opens in any browser without Ratchet. The title block has your logo and a field for the project, and your own remarks stand under the verdict. Add your own pictures (Ctrl+V works), or a view with "Put this view in the report" in the view menu. A chapter of a passed report can be left out, and the report says so. A printed report has page numbers, and the file name carries the revision.
- **Ratchet Studio**, the new page. Set up loads and supports by clicks, watch the stress while you drag, run the check, read one verdict, go back through history, compare versions.
- Keys: S adds a support, L a load, J a joint, A changes the analysis, M measures, R opens the report. `?` lists all of them. In Results, V steps through stress, safety factor and deflection, C opens the colours, Space plays the movement. H and I also act on the part under the pointer. On the start page the arrows walk through the parts, O opens a file, E the examples.
- A big part turns smoothly: the picture is coarser while it moves and sharp when it stands still. Text is larger on a 4K screen without scaling.
- From the page: change the size of an uploaded part (move a flat face, change a round hole or the radius of a rounded edge), find the lightest size, remove material, send files to a shop with a drawing (PDF and DXF).
- Tolerance, finish, threads or fits by hole size, and a note for the shop (Make > Tolerance and finish). They stand in the order text and on the drawing, and the number of pieces is kept with the part.
- The order card has a button that adds the drawing to the shop files, and says when none is in them.
- The order names the mass, also of a thin sheet and of several bodies with a material each. The drawing has the sizes of slots, countersinks, corner and bend radii, and its leaders go around other holes.
- **Picking faces:** all holes of one size, a pocket, a cutout, tangent or equal faces, or the opposite face with one click. Shift and drag takes the faces in a box, Alt and click only this one, Clear all of them out.
- Loads and supports: own weight, pressure growing with depth, moving supports, springs and elastic foundations, combinations of load cases. On the page each load and support is placed with one click on a face.
- Assemblies: one STEP file may hold many bodies, each with its own material and safety factor. Open such a file and the page asks: make every solid a part, joined where they touch, or use only one of them. Bodies from other STEP files can be added, up to five.
- Files with many parts: find a part by name, show only that part (key I), hide it (H), show all (Shift+H), and give one material to all parts. The results list the weakest part first.
- Files with many parts open faster, and more of the places where parts touch are found: a file of 37 parts takes 11 s instead of 43 s.
- A part's card lists its neighbours and how each is joined to it. A pair that nothing joins stands first, with a link that joins it.
- Choose parts: one click leaves out all screws, nuts and pins. Ratchet finds them by name and shape.
- Every joint shows its force and moment: bonded, contact, bolt and pin. Equal parts and equal joints stand in one row.
- A bolt from one click on its hole: nut, size and length are found, and the preload is suggested for the class you choose. The head and the nut can have a washer. A bolt may stand at any angle and in a slot, and one group may spread over several supports. Screws in tapped holes work too.
- Parts that only friction holds: when the load across them is more than friction can hold, the check says so before the solve, with both forces. A plate between two other parts, as in a clamp, is not judged this way, because something else may press on it.
- A bolted joint is checked for sliding, for coming apart and for the pressure under head and nut. Each has its own row, and says how much preload or which washer would do.
- A search for the lightest size shows the shapes it has tried, and the lightest that holds, while it still runs. On an uploaded part it searches and rounds the thickness itself, not the distance a face was moved.
- The lightest size found says when it stands at the end of the range you gave, so a wider range may give a lighter part. "Use the full range" sets it.
- After you stop a search, one button takes the lightest sizes that held so far.
- A part that fails offers "Find sizes that hold" under What helps. Thickness and corner sizes are ticked there from today's size up, so one click starts the search.
- Copy table under the chart over a size and under the shapes a search tried: the numbers go into a spreadsheet.
- Chart over a size draws sizes one can buy and has a button that takes the first one that holds.
- Make it lighter tries only sizes one can buy: plate thicknesses, or steps of 0.1, 0.5 or 1 mm (inch steps on an inch page). It lists each size before and after, brings the old ones back, and shows all tried shapes in a chart whose points can be clicked, also after Stop.
- The lightest size that still keeps its frequencies or its buckling factor; a distance that natural frequencies must keep from a motor speed (rpm or Hz).
- A limit for how far a point may move. Fatigue of a load that goes on and off, or pushes and pulls, from one load on the page.
- Natural frequencies of a preloaded part, harmonic response, random vibration, shock spectrum, motion over time.
- Heat, steady and over time; thermal stress; properties that change with temperature. There is no Pass for a part hotter than its strength is known for, nor for a peak that falls between two result times.
- Plasticity, large deflection, rubber and orthotropic materials.
- Thin shells: static, natural frequencies and buckling. Buckling with loads that stay constant (`preload`).
- Your own materials, with source and date. Brittle materials are judged by tension and compression instead of yield, fibre materials by the strength of each direction (maximum stress and Tsai-Wu).
- A new part no longer takes over the material of the last one by itself. The page offers it with one click: “Use 6061-T6 again”. The list of materials starts with the ones you used last.
- Point at a material in the list and one line compares it with the present one: yield, stiffness and the mass of this part.
- More materials: aluminium 6082-T6 and 6063-T6, steel S235JR, S355J2, C45 and 42CrMo4 +QT, stainless 316L, metal-printed AlSi10Mg, laser-sintered PA12, PEEK. The search also knows the names on a drawing or a data sheet: 1.4301, AISI 304, 1.7225, S355, Ti64.
- Hand checks of bolts and fillet welds from the support forces. On the page: “Check the bolts” and “Check the weld” on a support or a bolt connection; after a finished check they need no new solve.
- On the page, until now only for the AI: a load or a support on a circle or a box of a face; a thin sheet, with the side and the thickness measured on the part; the check across print layers, with one build direction for it and the manufacturing check; a probe held against a value you know (hand calculation, test, data sheet); limits beside the safety factor in “Find the lightest”; material values for each temperature.
- The page names what is closest to its limit (the part, the bolts, a weld, fatigue, the print layers) and lists it first.
- STEP files can be changed without a CAD program. IGES upload. A part can be saved and opened as a zip.
- Installers for Windows and Linux, and a window that connects your AI client.
- A Claude Desktop bundle source (`mcpb/`), `server.json` for the MCP Registry, a Cursor plugin.
- “Find any setting” searches the setup, also with the words SOLIDWORKS Simulation and Ansys Mechanical use.
- The section cut is filled and shows the stress inside, and names the force, shear and moment that go through it.
- Lowest, highest and mean value on a face, and the curve of a value along an edge, both as a CSV file. Your own ends for the color scale, a label at the lowest value, and a view of only what is above a value.
- Supports, loads and joints called the same say where they are: Fixed support left. Double-click a row, or press F2, to rename it.
- A support force says first which way it pushes, then how much of it goes sideways.
- A frequency, a stress and a safety factor have the same digits in the list, on the parts page and in the report: 102 Hz, 268 MPa, 1.29.
- US units: inch, lbf, psi, °F, on the page and in the report. The setup stays in mm and MPa underneath.
- A STEP file with surfaces only opens as a thin sheet. You give the thickness.
- The textbook cases grew to 107. `docs/textbook-cases.md` lists each value, its source and the difference.

### Changed
- **New colors.** Ratchet is neon blue instead of orange, and stress runs from deep blue over green and yellow to red, as in most analysis programs. Page, report, pictures and icon use the same colors.
- **A joint that holds the load but misses the needed factor** says so ("holds against sliding up to 1.48 times the load, needs 1.5") and no longer "slides". Failed bolts, welds and frames now have "What helps"
- **Waiting for a check.** The clock says how long is left at the pace of the solve, or the longest forecast before there is a pace, a joint says how much of its load it has reached, and the stress of the first mesh is shown while the second is solved. The time on the Check button covers the slowest of your last checks. The quick solve after a change and the drawing of a shape can be stopped, and a stopped shape drawn again. Pressing Support or Load before the shape is there says that it is still being drawn. A check that waits for another part says how long. The browser tab shows the time left, then the verdict.
- Studio opens a part with about 40 % less to load: nothing is read twice any more, and the part is asked for before the page has started.
- A STEP file is there about a second sooner, and every check starts sooner too.
- Live stress answers sooner after each drag.
- A large upload goes to the disk piece by piece and no longer fills the memory.
- Your AI needs fewer calls: a STEP import lists the faces at once, equal holes come as one group, and a status call waits for the end of the run.
- Your AI is told which face carries the highest stress and, when the safety factor fails, a call that changes the shape there. Result replies no longer say things twice.
- Your AI can send a short setup: faces, material, load and safety factor. Mesh size and stress check are filled in as on the page, usual wordings such as "fixed" are understood, and the reply says what was filled in. After a change of the shape it checks the saved setup again without sending it, and the preview shows the needed safety factor beside the new one.
- A material name such as "aluminium" is answered with the grades of that family and their yield strengths, so your AI can ask you which one it is.
- A part your AI draws, or a face it moves before there is a setup, comes back with a picture of the new shape and its face numbers.
- The picture your AI picks faces from shows every side: one view from above and one from below. Hidden faces no longer get a number at the outline, and dark lines separate the faces.
- When your AI starts a check, or asks you to agree to a changed load, the reply shows the supports and loads drawn on the part.
- The result comes with the end of the run: your AI waits for the check and gets verdict, numbers and pictures in the same answer.
- The assistant changes dimensions without asking, with Undo. A change of loads, supports, material or the needed safety factor waits for you.
- The report's calculation record uses the same words as the page.
- A solid part that is too weak by a wide margin reads Fail, even when the peak stress has not settled.
- A full check that refines by itself solves one new mesh per pass instead of two. Seven test parts together: 639 s instead of 836 s, with the same verdicts and safety factors.
- Roundings, bolt holes, and bonded or touching edges get finer elements by themselves. The peak stress then reads higher and is nearer to the truth: an angle with a 2 mm rounding 396 MPa instead of 354, safety factor 1.10 instead of 1.23. A Pass with little margin can turn.
- A finer size on a face, and `curvature_pts` from 16 up, now get finer with each pass too. A fillet whose stress had looked settled can now read Not proven: in our test part 73.6 MPa passed before, the finer mesh gives 79 MPa.
- Faster meshing results and pictures. The optional faster CalculiX (`pixi run fast-solver`) now builds on Linux too.
- If you built the fast CalculiX yourself, build it again: `pixi run fast-solver`. The old build can run out of memory without stopping and leave wrong numbers; the new one stops with a clear message.
- Parts from 0.1.0 open in 1.0 with their old results, marked as old. Do not open a part saved with 1.0 in 0.1.0 again: 0.1.0 ignores settings it does not know.
- Removing material is 2 to 4 times as fast on the test parts. With the default step the final shape is at most 0.5 % softer than before, or stiffer. You now get the stiffest shape found at the target volume, not always the last one.
- “Not proven” says how much the stress moved, what a finer mesh would cost, and has one button to go on from the meshes that are done.
- An old Pass can now read Fail or Not proven for these reasons, each with its own line: a bolted joint slides, opens or presses too hard under the head; friction is close to its limit; a part reaches 90 % of its limit for plastic strain in a contact; a bolt is not picked by the whole face around its hole; a body has no strength, so nothing judges it; the elements on a rounding are too large although two meshes agree, also when the highest stress sits on a sharp corner or a support edge and the rounding has nearly as much.
- The sharp edge of a part in contact, and a held edge, have no true peak stress. A narrow strip there is left out and judged by the pressure on the seat or by the support force. A rounding, hole or step that begins inside that strip still counts. When the stress on the edge keeps growing with smaller elements (24 % in one test) and the strip cannot be left out, the result reads Not proven and says why.
- A body with a stress and plastic strain curve is judged by its plastic strain, 1 % unless you set a limit.
- A result whose loads and support forces are more than 2 % apart reads Not proven and says by how much. 152 healthy runs stayed under 0.01 %.
- A result says when another version of Ratchet made it. Its verdict stays.
- A check with contact ends in a time you can wait for. When a finer mesh would take more than about 5 minutes more, the check stops there, compares the mesh it has with one coarser, and names the element size to try next. On two virtual cores a bolted lap joint had no end after 45 minutes before and now ends in about 2, a pin in a clevis in 4 to 5 minutes (31 before). Such a stop can read Not proven.
- Faster on Windows: the page is there about 2 s after a start, and pictures are drawn when you open them. A STEP file with one part opens in 1.1 s instead of 2.2 s. A plate with 720 holes needs 0.7 GB instead of over 4.5 GB.
- The forecast says “at least” where it cannot know more, and says nothing until checks have been timed on your PC.
- A deflection that has not settled, and that has no limit in your setup, no longer blocks a pass by wide margin. It raises the margin the part needs instead.

### Fixed
- Refusals and failed checks have the button for what they ask: Add a support, Use 3.2 mm and check, Open the analysis, Change the time limit, Check again
- A warning under a result has a button too: Add a support, Open the load, Change the element size. With one setup step missing, the results offer that step directly
- A file that is refused keeps its reason on screen, with the button for another file
- A report, drawing or order that is refused offers what is missing: Check, Choose a material, Make STEP file
- “What helps” has buttons for every limit a part can miss: buckling, fatigue, print layers, a temperature that is too high and strain that stays. It was empty for most of them
- A double click into a number selects all of it: 150 typed over 20 no longer becomes 20150. A temperature no part can have is asked again

- A run that was stopped, failed or reached its time limit also ends every program its solver had started. Before, they could solve on and keep the files of the part locked.
- A full disk no longer leaves a half-written file in place of a good one.
- One CAD program that hangs no longer holds up the connection to the others, and a connection that broke is made again.
- The stress that is judged must be the highest von Mises stress. A lowest or an average stress is refused: a part in compression could read Pass at any load.
- **Clicks on the part were lost** after a result with values below zero, such as Move in X: those faces did not answer, in Setup neither.
- Stopping a run your AI started no longer takes back what you changed in the setup meanwhile.
- A load that sits on its own support, and a wrong number in the setup, are refused in plain words.
- “Leave out” now works on a part you added, not only on the solids of one file.
- A bonded joint between parts of different size no longer says that part of it is not joined when it is.
- A first finer mesh that does not fit into the memory ends the check with a result and the next step. Before, it ended with an error. The same now when CalculiX stops for lack of memory without saying so: before, the message was that a part is not held.
- "Make it lighter" leaves out a shape on which a loaded or held face cannot be told for sure, and goes on. Before, the whole search ended.
- Your AI no longer reads "awaiting upload" for an example or a part drawn in Ratchet.
- A bent part and "Play" move again after a face was colored or a zone was hatched. Before, the body could stand still or be drawn flat.
- A load or support on a small circle or box: when the coarser of two meshes is too coarse for it, the check goes on with the finer one instead of ending with an error.
- A probe stays at the point you clicked, and a circle or box moves with its face when the part changes.
- A circle or box on a face can be pulled on the model, its middle and its size. It snaps to the middle of the face, to holes and to edges, and can sit around a hole like a bolt head. Ctrl+Z takes the last pull back.
- A circle or a box on a face shows its distances from the edges on the model; click one to type it. The search finds "Circle on a face" and "Box on a face".
- A circle around a bolt hole takes the size of the bolt head or the washer from a list.
- A circle or box too small for the mesh says so at once, and one click sets a mesh fine enough for it on that face.
- The card says how much of the face a circle or box covers, and the force a pressure on a flat face adds up to.
- A support or load around a hole is copied to all other holes of that size on the face with one click.
- Three parts that meet in one edge can all be bonded to each other.
- Bodies that pass through each other, and joints that a pull would open, are named.
- Typed units are converted: `9,000 lbf` or `2 in` in a field.
- Undo after a change of a bolt or weld no longer brings back a result of the other setup.
- Removing material with a rotation load is refused with the reason: it cannot be computed right yet.
- Uninstall also removes the caches of Ratchet's window.
- A face the mesher cannot triangulate stops the run and is named. It never gives a wrong volume.
- Slivers in the mesh.
- A solve that failed without an error, with almost no movement or support force under a real load, stops the run. It gave a result before.
- Buckling: a factor near the end of the list could be left out. A thin tube could lose one of two close factors.
- Size search: a limit at or below zero was read the wrong way round, “lighter than before” compared with the middle of the ranges instead of the part as it is, and a changed size that was not in the search went back to its default in the trial shapes. A search that finds nothing now says why and leaves the checked result.
- 3-axis milling: a rounded corner between a floor and a wall is no longer refused as a too tight inside corner. A bull-nose or ball cutter makes it from above, and the sharp corner was allowed already.

### Not in yet

- No fluid flow (CFD), no thermal radiation, no metal 3D-printing tool, no macOS, no phone layout.
- No strength check for rubber. Read the stresses and hold them against the maker's data.
- Fibre materials: one direction per part, so no stack of plies and no peeling between them. No safety factor with vibration, fatigue or large deflection, or beside a rubber part.
- Live stress while you drag is for single linear parts, and it is a first estimate. The movement it shows can be up to 33 % too small; the page says so where the mesh is too coarse to bend like the part. Press Check for the result.
- Contact on CalculiX: parts that friction holds move a little too easily on each other before they slide. Two pressed blocks: up to 27 % more sideways movement, the most with elements as large as the part is thick. The result says so when it matters. Smaller elements reduce it.
- The drawing has no sizes of pockets, steps and chamfers and no tolerance of a single size.
- A CAD script from the AI runs on your PC without a sandbox. Read it before you accept it.

## [0.1.0] - 2026-12-16

### Added

- First public release: free, open-source (GPL-3.0-or-later) FEA for single parts, driven by your own AI assistant over MCP. No account, no cloud, no AI of its own.
- Analysis types: static, vibration (modal), buckling and a fatigue estimate; a size optimizer and a topology optimizer; tube frames and trusses; 3D-print strength; mating-part connections (bonded, contact, bolt, pin).
- DFM (manufacturing) checker with process classification and geometry checks.
- MCP server over streamable HTTP (`http://127.0.0.1:8081/mcp`) and stdio. Setup for Claude Code, Claude Desktop, Codex and Antigravity is in `MCP.md`.
- Local web console on localhost with 3D results.
- Benchmarks: 50 cases and 94 checks against textbook and NAFEMS results, all within tolerance, worst error 2.32 %.
- CI on Windows and Linux.

[Unreleased]: https://github.com/ratchet-design/ratchet/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/ratchet-design/ratchet/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/ratchet-design/ratchet/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/ratchet-design/ratchet/releases/tag/v0.1.0
