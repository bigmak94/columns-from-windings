# Columns from windings: one flat mesh for every column of a scroll

[![tests](https://github.com/bigmak94/columns-from-windings/actions/workflows/tests.yml/badge.svg)](https://github.com/bigmak94/columns-from-windings/actions/workflows/tests.yml)

Unrolling programs deliver a scroll winding by winding, each one flattened by itself. One turn of a scroll is 3 to 20 cm long, and a column of writing with its margins is 7 to 8 cm wide. So half of the columns or more are cut by a seam (PHerc. 1667: 16 of 21): their lines break off at the edge of one winding and go on in another file that does not fit.

These programs close that gap. They join all windings of a scroll, with their ink maps, to **one long surface**, find **where the columns stand**, and write **one flat tifxyz mesh and one picture for every column**, true to size, with a 1 cm scale bar, and a banner of the whole scroll with the numbers of the columns. They also say where an unrolling cannot be right, and they need no ink for that.

A processor is enough. The programs have learned nothing, and nothing is drawn by hand.

![PHerc. 1667: single windings, and what the programs make of them](pictures/pherc1667.jpg)
*PHerc. 1667. Above: five of the 19 published surfaces with their ink maps, one by one. Below: columns 11 to 17, cut from the same papyrus. Beige: no papyrus. White: the published ink map holds nothing there.*

## Try it

```
git clone https://github.com/bigmak94/columns-from-windings
cd columns-from-windings
pip install -r requirements.txt
python showcases.py run 172     # half a metre of PHerc. 172: 17 MB to download, about a minute
python showcases.py run 1667    # PHerc. 1667 from 19 single windings to 21 columns: 80 MB, a few minutes
```

Then open `showcases/172/out/columns/banner.png`. How to give it your own windings: [Use](#use).

![A column that runs over a seam](pictures/seam.jpg)
*Column 12 of PHerc. 1667. Left: the end of winding w029 and the beginning of winding w028 as they are published. Right: the column. The red marks show where the seam runs.*

## Public scrolls

Surfaces and ink maps come from the open data of the Vesuvius Challenge. We have neither unrolled nor read them. The table can be repeated with `python showcases.py run 1667 1667-merged paris4-all 172`; every number in it is printed by the programs. Their random numbers are fixed; on another processor a last digit can change. `python showcases.py list` shows all examples, results go to `showcases/NAME/out`. PHerc. Paris 4 fetches 780 MB and needs 4 GB of memory and some 3 GB of disk; `paris4` writes only its last 24 columns.

| | PHerc. 1667 | PHerc. Paris 4 | PHerc. 172 |
|---|---|---|---|
| it begins with | 19 published surfaces and their ink maps | the spiral output, one surface | one strip |
| length on the papyrus | 1.63 m | 11.76 m | 0.48 m |
| a column every | 74 mm | 76 mm | 68 mm |
| evidence for that rhythm | 22 | 94 | 6 |
| the same in shuffled scrolls | 18 the best of 200 | 30 the best of 20 | reached by 0.5% of 200 |
| columns written | 21, 1227 cm² | 153, 17024 cm² | 6, 385 cm² |
| true to size: as published | 66% (the organisers' merged surface) | 78% | 95% |
| true to size: joined surface | 92% | | |
| **true to size: columns** | **94%** | **94%** | **97%** |
| folded over | nothing | nothing | 0.02% |
| the sheets beside a place lie where they have to | 91% | 97% | 89% |

*Rhythm:* columns of a book stand at nearly the same distance from each other. The evidence is the natural logarithm of how many times likelier the marks are with a row of nearly evenly spaced gaps than with no gap at all. Beside it stands what the same scroll shows when its pieces are shuffled, 20 times, or 200 times if the answer is not clear at once. If none of the shuffled scrolls reaches the evidence, there is a rhythm; up to one in twenty: probably one; more: none that can be told from chance.
*True to size:* share of the papyrus that has its true size within a tenth in every direction, measured in space on the surface itself.
*The sheets beside a place:* in a roll the next sheet further in lies one turn further on, the next one further out one turn back. More about this under "It says when it does not know".

The published surfaces run on through the air where the outer turns of PHerc. 1667 have broken away on one side. So "cm²" here means surface, not papyrus; the ink map is empty there.

All columns are written, also those at the torn beginning of PHerc. 1667 whose borders are not sure (the first six: .25 to .62; the program says so).

![Banners](pictures/banners.jpg)

**A whole damaged scroll, without any ink.** The [public windings](https://github.com/ArcheyChen/herculaneum-first-pass-sheets) of PHerc. 846A, 86 of them, fall into 203 loose pieces (1 scrap of 62 nodes is left out). They become one surface of 9.3 m in a few minutes. 81 of the 84 seams are found; the program names the others, all at the outer end. At the median seam 44% of the ends of rows meet the next winding, at 17 seams less than 30 %: where papyrus is missing nothing can meet. Where two windings lie side by side on the finished surface, the papyrus is 0.05 mm apart (median), at 25% of these places more than 1 mm, most of them where it is torn. The unrolling itself is sure of its sheet (confidence 80 and more) on 14% of this papyrus. The picture is what `join_windings.py` leaves beside its result: the colour changes from winding to winding, and a line follows every centimetre of height in the scan. The damage repeats from winding to winding, as it must.

![PHerc. 846A: all windings as one surface](pictures/pherc846a.png)

## What exists already

- [scroll-columns](https://github.com/sohan-bhat/scroll-columns) (December 28, 2026) comes nearest. It finds the gaps between the columns in the ink maps of all windings and cuts the published meshes along them as they are. It also numbers the lines of writing, which we do not. Both programs side by side: [below](#against-the-published-edition).
- [vesuvius-gpchain](https://github.com/jo-tud/vesuvius-gpchain) cuts a fitted surface into flat pieces of equal length. [gp_submission](https://github.com/ScrollPrize/villa/pull/2799) cuts at places given by hand and checks the finished folder.
- [sheetwalk](https://github.com/musicowololo-source/sheetwalk) draws all windings of a scroll as one picture (`read --overview --join --map`). [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled) shows its own unrolling of PHerc. 139 as one strip in the browser; its meshes are single turns. [HerculeX](https://huggingface.co/datasets/broekzak/herculex_sheets) publishes whole scrolls as strips.
- [winding-join](https://github.com/phantom755/winding-join) makes a small mesh over one seam, where two windings overlap.
- The team's own [`flatten_spiral_checkpoint.py`](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) exports one surface from a spiral fit. Where such a merged surface exists, joining is not needed: `flat_columns.py` takes it as it is.

New here, as far as we know: one tifxyz mesh of a whole scroll out of single windings, torn ones too; columns that run over a seam laid flat as one piece, true to size; and a check of a whole surface by the lengths of its turns, which needs neither ink nor a known truth.

## Against the published edition

Where the columns of a scroll truly stand can hardly be known. For PHerc. 1667 it is: nine papyrologists have published 18 of its columns ([Angelotti et al. 2026](https://arxiv.org/abs/2606.29085)), and nerln has [found the places of 1,682 of these letters](https://github.com/nerln/pherc1667-letters) on the published windings. Here is how many of them stand in the right column. scroll-columns got the same 19 windings and the same ink maps as our programs.

| | in the right column | cut by a border |
|---|---|---|
| `join_windings.py`, then `flat_columns.py` | **1,682 of 1,682** | 0 |
| `flat_columns.py` on the organisers' merged surface | 1,678 of 1,682 | 14 |
| scroll-columns (`b6aff91`) | 1,664 of 1,682 | 8 |

![Where both programs put the borders, and where the letters stand](pictures/letters.jpg)
*All of PHerc. 1667, in two rows, on our joined surface with its ink map. Every dot is a letter of the edition. Our numbers are smaller by one: column 4 here is column 5 of the edition.*

Both programs find all 18 columns, none missing between them and none too many, and from column 8 on their borders agree. They differ where the scroll is torn and little of its ink is seen: there three borders of scroll-columns run through the writing. These are few places, and PHerc. 1667 is one of the scrolls on which our programs were tried while they were written, whereas the author of scroll-columns had set it aside for the test. The places of the letters served for this count only.

To count again, take `letters.csv` from the repository of nerln. In columns with a margin the letters beside a border lie twice, so cut them without one. The second program takes the meshes of any tool.

```
python flat_columns.py showcases/1667/out/joined/long showcases/1667/out/joined/ink.tif NOMARGIN --um 7.91 --gaps showcases/1667/out/columns/gaps.json --margin 0
python tests/letters_in_columns.py NOMARGIN showcases/PHerc1667 letters.csv --um 7.91 --map-um 2.399
```

## Against the organisers' merged surface

The organisers have merged PHerc. 1667 as well, by their own means and from the same windings. So here only the joining and the laying flat differ. 13 of 21 columns lie alike: 91% to 94% of the papyrus of each of them is within 25 um of the other surface, and the two flat pictures put the same place 0.24 to 0.40 mm apart (median; 0.43 to 1.76 mm in 95 %). Not alike: columns 1, 2, 3, 4, 5, 6, 10, 12 (38% to 92% within 25 um, 0.5 to 32.5 mm apart). (`python tests/compare_columns.py showcases/1667/out/columns showcases/1667-merged/out/columns --um 7.91`).

In the torn beginning the two disagree, and there the turns tell them apart: on the merged surface the outermost turns are up to 6 mm shorter than turns further in, which no roll allows. On the joined one there is no such place.

![The scan in cross-section across a seam, with both surfaces](pictures/section.jpg)
*The scan of PHerc. 1667 in cross-section (XY) where winding w029 ends and winding w028 begins, at a quarter, the middle and three quarters of the seam's height; the places follow from that rule and are not chosen by eye. Above: the scan alone. Below: with both surfaces, the organisers' in blue, ours in red and yellow; the colour changes from one winding to the next.*

## A scroll that was unrolled twice

Nobody knows the true columns of these scrolls to the millimetre. But PHerc. Paris 4 has been unrolled twice, by different means, and its ink has been read by different networks. What comes out alike on both ways hangs neither on one unrolling nor on one network nor on the joining.

| | the 136 single windings that the author of sheetwalk has published, joined here | the organisers' spiral surface, as it is |
|---|---|---|
| ink map | `ink3d-20260926084000-student-v12A` | Hecate |
| long surface | 12.95 m | 11.76 m |
| columns | 165, one every 78 mm | 153, one every 76 mm |
| borders with one of the other way within 6 mm of the same place of the papyrus | 64 % | 60 % |
| the same for borders that the program calls .9 sure or more | 77 % | 76 % |

By chance it would be 15 to 30 %. If both ways are equally good and err independently, about seven borders in ten are right on each of them, and eight or more in ten of the sure ones. They agree more often where the unrolling was sure of its sheet: at 37 of 46 borders with a sure sheet on half of the papyrus beside them or more, at 45 of the other 83. The first way takes 27 minutes on a small Mac, from the ink maps to the last column. (The first way was computed with the version of the same afternoon, in which loose pieces were not yet placed by the sheets beside them.)

## Use

Python 3.10 or newer.

```
pip install -r requirements.txt

python join_windings.py OUT W001=w001.jpg W002=w002.jpg ... --um 9.362
python flat_columns.py OUT/long OUT/ink.tif COLUMNS --um 9.362 --scroll PHerc0000
```

- `W001` is a folder in the tifxyz format (`x.tif`, `y.tif`, `z.tif`, `meta.json`), the picture behind `=` its ink map: tif, png or jpg of any size that covers the whole grid, light = ink, 0 = nothing there. (In a map of ink and 0 only, black and white, the 0 is taken for papyrus without ink. Maps with numbers after the point go from 0 to 1.) A winding without a map: `W001` alone. If dark is ink in your maps, give `--dark` to the program that reads them first; the map that `join_windings.py` writes is light = ink again.
- Give the windings in the order of the scroll, from the inside or from the outside. They may overlap, end raggedly, fall into pieces, be stored mirrored or upside down. For bash and zsh: `python join_windings.py OUT $(for w in windings/w*; do echo $w=$w/ink.jpg; done) --um 9.362`; the names have to sort in the order of the scroll (w009 before w010) and hold no blanks.
- `--um` is the size of a voxel of the scan in which the *windings* lie, not of the one in which the ink was read (PHerc. 1667: 7.91, not 2.4). In the open data it stands at the end of the name of the mesh (`...-7.91um.tifxyz`). If `meta.json` holds `voxel_size_um`, it can be left out.
- `--left`: a few scans are stored left-handed (`left_handed_coordinates` in the catalogue: PHerc. Paris 4 `20230205180739` and `20230206171837`, PHerc. 500P2 `20250821110041`). For windings in them give `--left` to `join_windings.py` and `flat_columns.py`, otherwise the writing comes out mirrored.

| Program | takes | writes |
|---|---|---|
| `join_windings.py` | all windings, with ink maps if there are any | `long/` (one tifxyz surface), `ink.tif`, `look.png` (everything at a glance), `winding.tif` (which winding every node comes from), `windings.json` (how well every seam fits), `layout.npz` |
| `flat_columns.py` | a long surface and its ink map | `column_01.tifxyz`, `column_01.png`, ..., `banner.png`, `left_over.png` (which papyrus is in no column), `gaps.json`, `columns.json` |
| `carry_ink.py` | a long surface that exists already, and single pieces with ink maps | an ink map of the long surface |
| `column_find.py` | `strip.npz`, which `flat_columns.py` writes | only the gaps between the columns |
| `to_vc3d.py` | a folder with meshes, and the scan in which they lie | a project of VC3D, `COLUMNS.vcproj`, and its store with the meshes, `COLUMNS.vcobj` |

```
python carry_ink.py LONG ink.png W001=w001.jpg W002=w002.jpg ...
python column_find.py find COLUMNS/strip.npz gaps.json
```

A place of a winding is found again on the long surface with `from join_windings import to_long; rows, columns = to_long("OUT/layout.npz", "W001", rows, columns)`.

To ask only whether a surface lies right, with no ink map and nothing written: `python flat_columns.py LONG --um 9.362` (under a minute; more under "It says when it does not know").

Without a usable ink map the borders can come from elsewhere: `python flat_columns.py OUT/long - COLUMNS --um 9.362 --gaps gaps.json`, and `gaps.json` may be written by hand: `{"gaps_mm": [12, 86, 160]}` makes two columns. The numbers are millimetres on the papyrus from the left end of the surface; `"lean": -0.02` beside them says that the gaps move .02 mm to the left for every mm downwards.

## In VC3D

The meshes are ordinary tifxyz folders, so [VC3D](https://github.com/ScrollPrize/villa) takes them: `File > Stores > Import from Folder...`, with 1 as the scale. Without a click:

```
python to_vc3d.py COLUMNS SCAN.zarr --vc3d path/to/VC3D
```

`SCAN.zarr` is the scan in whose voxels the meshes lie, a folder or a web address. VC3D makes the project itself, says which mesh it cannot take, and stays open with the first column on the screen. Tried with the ready-made version `c82f1a9` of December 28, 2026, on Windows, with a scan on the disk: it takes all 21 columns of PHerc. 1667.

![The columns of PHerc. 1667 in VC3D](pictures/vc3d.jpg)
*Left: the columns of PHerc. 1667 in two cross-sections in the window of VC3D. Every line is a column, the orange and yellow one is column 10. Middle: column 10, drawn from the scan by VC3D's own `vc_render_tifxyz`, 63 µm a pixel. Black: no papyrus, or heights at which this scan holds nothing. Right: the picture that `flat_columns.py` writes.*

## How it works

**Joining.** Which winding lies further out, which way its rows are read and where the top of the page is follow from the spiral: the writing of a roll stands on the inner side and goes on inwards. At a seam every row that ends is led on along its own bend until it meets the next winding *on the same sheet* (37 um across plus 4 % of the way it was led on, 81 um at most). The next sheet is usually 120 to 180 um away but often nearer, so a seam has to hold over many rows. At a tear a row may touch the winding beside it instead of the one that goes on; at 104 of 1,531 seams of 15 public scrolls that is so for most of the rows that touch anything. These rows are found and left out. A winding of a damaged scroll is not one piece: every loose piece gets a turn and a shift of its own, held by the seams, by the tears, over which the papyrus is led on flat, and by its height in the scroll. Pieces that hang by neither a seam nor a tear are held by the sheets beside them in the roll: the next sheet further in lies one turn further on, and at the same height of the page. How long the turns are is measured where papyrus hangs together all the way round; elsewhere they go on growing from there. (`--as-laid` leaves such pieces as far apart as the unrolling has put them. What it leaves free for lost papyrus is a guess, and mostly too little.) Then all pieces are laid flat together: a net over the papyrus whose triangles keep their true size and shape, with seams and tears as springs.

**Columns.** Millimetres are measured on the papyrus from node to node, not in the grid, which can be off by a tenth and more. A single gap between two columns cannot be told from damage or from a place where no ink is seen; the row of all gaps can. How far the columns lean is found in the same way. Every column is cut along its leaning gaps with a margin and laid flat as rigidly as possible ([Liu et al. 2008](https://doi.org/10.1111/j.1467-8659.2008.01290.x)). Places stretched more than 1.6 times are left out as torn. That catches leaps over several sheets; a step to the sheet beside it stretches the surface only about 1.2 to 1.4 times and stays in.

## It says when it does not know

- **For the whole surface, without ink and without a known truth.** In a roll the next sheet further in lies just one turn further on, and a turn is always shorter than the one round it, however crushed the scroll is: papyrus keeps its length. (Within some per cent: it has not shrunk evenly, and a crumpled sheet is longer than the smooth mesh over it.) The programs ask this at some 55,000 places. They say on how much of the surface it holds, for every winding and every column too, and from where to where the turns are too short. On PHerc. 846A as the unrolling has laid it 98 % of the places are in order, and yet every turn of the outer 1.5 m is too short, by up to about 35 mm: papyrus is lost there, and the loose pieces lie too close together. No seam shows that. `join_windings.py` now puts such pieces where the sheets beside them say. There the check proves nothing any more, because the pieces were laid by the same rule; the proof is the cut-out test below. Any long surface can be asked, also one that was not joined here.
- **For every seam:** over what share of its rows the two windings meet. A winding that meets nothing is named, and whether its distance is known from the sheets beside it or not at all. On the finished surface the distance in space is measured as well wherever two windings lie side by side; where it is more than 1 mm, no writing goes on over the seam.
- **When a winding is missing in the list.** The rows of the winding before would then have to go on for .35 to .94 mm before they met anything, at right seams it is within .03 mm in 93 of 100 (237 windings of 15 scrolls, one left out at a time). Where that happens the program measures how far away the next sheet lies. If it is more than one and a half times as far as elsewhere, it asks for the missing winding.
- **For the whole scroll:** whether its rhythm can be told from chance. On the eight other strips of the unrolling of PHerc. 172 shown above (`20251115002740` to `...748` without `...745`), where a few lines can be seen at best, the answer is `NO RHYTHM THAT CAN BE TOLD FROM CHANCE`; `python showcases.py run 172-none` repeats one of them.
- **For every gap,** if there is a rhythm: how sure it is. A column more than a quarter wider or narrower than the others gets a remark.
- **For all papyrus:** how many cm² are in columns, how many were left out as torn, how many are in no column, and where (`left_over.png`). Papyrus before the first and after the last gap gets no mesh of its own; it stays in the long surface.
- **For every column** (`columns.json`): the windings it is made of, how well they fit, how much of it is true to size, folded over, or left out as torn, and on how much of it the unrolling was sure of the sheet, if the windings bring a `confidence.tif` along.

## Tests

Three made-up scrolls whose truth is known at every place, and one real one that was damaged on purpose. Each test prints what it asks and `ALL GOOD` at the end. GitHub runs the first three after every change, the second and third on Linux, Windows and macOS. In a fork of this repository the examples of the guide can be repeated there as well (Actions, tests, Run workflow).

```
python tests/test_join.py        # 13 windings in 29 loose pieces: squashed, leaning, bent, torn, some stored mirrored or upside down; two of them end at a tear beside the next sheet (some minutes, 420 MB)
python tests/test_columns.py     # a leaning book on a bent and stretched grid; a map without columns, an empty one, one that belongs to another surface (some minutes)
python tests/test_carry.py       # seconds
python tests/test_cut_out.py OUT W023 W024 ... W065 --um 9.362   # real papyrus: windings of PHerc. 846A (`python showcases.py run 846a` fetches them); some ten minutes
```

*Joining,* tried on seven different scrolls (`SEED=1` to `7` before the command, without it 3), all good. In 95 % of all places the joined surface lies within one voxel of the true sheet; over its whole length of 1.6 m it is off by .43 to .53 mm along the scroll and by .50 to .60 mm up and down. Two places 10 mm apart are off by .19 to .24 mm, over a seam by .13 to .48 mm. The rows that touch the winding beside them are found at both torn windings, 216 or more at each, and a winding left out on purpose is asked for every time. When 30 or 45 mm of papyrus are cut out in secret, the turns are said to be 29 and 44 mm too short. When 30 mm are cut from top to bottom out of the outer four windings, and their halves are stored 9 to 19 mm too close together, the program lays 95 % of them within 1.1 mm of their true place.

*Loose pieces, on real papyrus.* From the outer eight of 43 sound windings of PHerc. 846A a strip of 30 mm is cut out from top to bottom, and the halves are stored 6 to 22 mm too close together. Where they belong is known from the windings before the cut. With the sheets beside them every gap comes out right within 1.4 mm along the scroll and 4 mm up and down, and the outermost half lies 9 mm from its true place, the farthest one 10 mm. As stored the gaps are off by 8 to 36 mm and the outermost half by 147 mm. Harder: 45 mm from the outer twelve windings, the halves pushed together or apart by up to 22 mm (`--outer 12 --wide 45 --push -25 25 --place .6 --seed 2`). The gaps come out right within 2.7 mm along the scroll and 6 mm up and down, and no half lies more than 3.6 mm from its true place; as stored, up to 98 mm.

*Columns.* All 14 gaps are found, the farthest is 2.5 mm off. Of 1,016 distances on the flat pictures nine in ten are right within .3 %. Ten strips of marks without columns: none is taken for a book.

These scrolls are easier than real ones: their sheets are as thin, but nowhere stuck together, and every tear is clean.

## What it does not do

- It does not mend an unrolling. If a winding changes over to the neighbouring sheet, so does the column. Where a single winding does so, it meets the one that lies there already, and the turns show it. If all windings change over along one line, every turn stays in order, and nothing here notices.
- Where hardly any ink is seen, the borders of the columns are estimates.
- Papyrus is not led on over gaps of more than about 1.1 mm at a seam and over tears wider than 16 mm. What lies beyond is held by the sheets beside it, less exactly: some millimetres along the scroll, and up to a line of writing up or down. Windings of fewer than 300 nodes are left out.
- Columns are sought 36 to 130 mm apart, from the middle of one gap to the middle of the next.
- An ink map of another piece is noticed only if its shape does not fit the grid.
- The lengths of the turns tell of papyrus that is missing at one place from about 5 mm on, up to about a third of a turn. More than that can go unnoticed or be put at the wrong place.
- It reads no letters.

## How it was made

The programs, the tests and this guide were written with Claude Code (Claude Opus 5.6).

## Licence and sources

Code: MIT. The pictures in `pictures/` are made from the data below and stay under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): `pherc846a.png` from the windings of ArcheyChen, the others from the open data of the Vesuvius Challenge. `showcases.py` fetches the following files from [its store](https://scrollprize.org/data); nothing of them is included here.

- PHerc. 1667: nineteen published surfaces, w011 to w041, sixteen of about one turn and three of about five (w013, w018, w023), and the merged surface `20260612121456`; ink maps by the organisers' network [`ink_canonical_2um`](https://huggingface.co/scrollprize/ink_canonical_2um). The surfaces lie in scan `20231117161658` ([EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt)), from which the cross-sections are drawn as well.
- The letters of PHerc. 1667 in `letters.jpg`: the reading of Angelotti et al. 2026, placed by [nerln](https://github.com/nerln/pherc1667-letters); CC BY-NC 4.0.
- PHerc. Paris 4: spiral output `20260926044226`; ink map by [Hecate](https://huggingface.co/scrollprize/hecate).
- PHerc. 846A: windings by ArcheyChen, [herculaneum-first-pass-sheets](https://github.com/ArcheyChen/herculaneum-first-pass-sheets) v1.0.0, made with [sheetwalk](https://github.com/musicowololo-source/sheetwalk); CC BY-NC 4.0. This one comes from there, not from the challenge's store.
- PHerc. 172: strips 3 and 5 of the unrolling `20251115002740`; ink maps `timesformer_scroll5_november19`.

Please cite:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. Vesuvius Challenge - CT Scans of Herculaneum Papyri. Vesuvius Challenge.

> Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT. https://doi.org/10.48550/arXiv.2304.02084
