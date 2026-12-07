# Benchmark summary: local best config vs cloud baseline

Local: `best` (experiment name `q35-adv25`), Qwen3.6-35B-A3B 4-bit on mlx_lm.server, on one Mac.  
Cloud: `cloud` (`cloud-gpt-6-luna`), the same browser layer with GPT-6 Luna deciding each step.

Built from the per-task result lines of the original run logs. When a task ran more than once for a brain, its latest run counts; pass counts and medians are over the tasks both brains ran. Tasks from the original suites that are tied to one region (its government, law and history sites, or a place there named in a task or check: 85), are left out everywhere. Runs that ended on a model-service error (the API or the local server failing, not the agent) are left out: 1 local, 2 cloud. Most runs were made with `AGENT_NETWORK=1`. No page contents are included.

## By suite

| Suite | Tasks run by both | Local pass | Cloud pass | Local median steps | Cloud median steps | Local median s | Cloud median s | Local, every run | Cloud, every run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lookups1 | 20 | 16/20 | 19/20 | 2 | 3 | 32.8 | 18 | 18/26 | 19/20 |
| lookups2 | 20 | 17/20 | 19/20 | 2 | 3 | 29.8 | 19.2 | 17/20 | 19/20 |
| widgets1 | 12 | 11/12 | 10/12 | 3 | 9.5 | 35.6 | 37.5 | 15/24 | 10/12 |
| widgets2 | 12 | 7/12 | 10/12 | 9.5 | 8.5 | 104.8 | 33.2 | 23/48 | 10/12 |
| widgets3 | 11 | 7/11 | 9/11 | 3 | 8 | 32.7 | 33.8 | 13/22 | 9/11 |
| widgets4 | 10 | 6/10 | 7/10 | 2.5 | 12.5 | 42 | 49.9 | 9/14 | 7/10 |
| forms | 0 | - | - | - | - | - | - | - | - |
| **Kept suites** | 85 | 64/85 | 74/85 | 3 | 7 | 40.7 | 27.2 | 95/154 | 74/85 |
| **Overall** (every task both ran, all suites) | 194 | 120/194 | 157/194 | 4 | 8 | 45.2 | 33.5 | 191/380 | 157/194 |

`forms` has no runs by either brain yet. "Every run" counts repeats too: the local agent was run several times on some widget suites, and its pass rate across all those runs is lower than on the latest run of each task, so read the latest-run numbers as an upper estimate.

## Per task (kept suites)

| Task | Suite | Local | Cloud |
|---|---|---|---|
| h18-aberdeen-history | lookups1 | PASS, 2 steps, 20.1 s | PASS, 2 steps, 11.3 s |
| h18-baa-about | lookups1 | PASS, 2 steps, 24.2 s | PASS, 2 steps, 13.8 s |
| h18-bakita-kuhusu | lookups1 | fail, 3 steps, 54.1 s | PASS, 2 steps, 16.8 s |
| h18-bas-istoriia | lookups1 | PASS, 3 steps, 50.9 s | PASS, 3 steps, 18.9 s |
| h18-bnc-cronologia | lookups1 | PASS, 14 steps, 101.8 s | PASS, 3 steps, 16.3 s |
| h18-bpl-history | lookups1 | PASS, 2 steps, 18.9 s | PASS, 4 steps, 23 s |
| h18-dbp-pengenalan | lookups1 | PASS, 2 steps, 41.2 s | PASS, 3 steps, 35 s |
| h18-euskaltzaindia-historia | lookups1 | PASS, 4 steps, 75.8 s | PASS, 5 steps, 26.7 s |
| h18-glamarchives-cbam | lookups1 | PASS, 2 steps, 14.3 s | fail, 2 steps, 39.2 s |
| h18-ju-about | lookups1 | PASS, 4 steps, 65.5 s | PASS, 3 steps, 17.2 s |
| h18-lilypond-authors | lookups1 | PASS, 2 steps, 18 s | PASS, 2 steps, 9.1 s |
| h18-lnob-vesture | lookups1 | fail, 8 steps, 107 s | PASS, 15 steps, 68.5 s |
| h18-metie-history | lookups1 | PASS, 2 steps, 15.2 s | PASS, 11 steps, 66.6 s |
| h18-naoj-history | lookups1 | fail, 3 steps, 33.3 s | PASS, 8 steps, 36.4 s |
| h18-nbs-zgrada | lookups1 | PASS, 3 steps, 39.7 s | PASS, 3 steps, 21.1 s |
| h18-rag-historia | lookups1 | fail, 2 steps, 31.2 s | PASS, 2 steps, 12.5 s |
| h18-rothamsted-history | lookups1 | PASS, 2 steps, 18.9 s | PASS, 3 steps, 16.3 s |
| h18-sbpc-historia | lookups1 | PASS, 2 steps, 24.5 s | PASS, 2 steps, 11.7 s |
| h18-tg4-buneolas | lookups1 | PASS, 4 steps, 53.8 s | PASS, 2 steps, 9.2 s |
| h18-wat-inleiding | lookups1 | PASS, 2 steps, 32.2 s | PASS, 12 steps, 50.7 s |
| h19-aal-historia | lookups2 | fail, 20 steps, 185.6 s | PASS, 20 steps, 99.8 s |
| h19-akadeemia-ajalugu | lookups2 | PASS, 2 steps, 59 s | PASS, 3 steps, 12.9 s |
| h19-astro-historia | lookups2 | fail, 2 steps, 22.5 s | PASS, 3 steps, 23.8 s |
| h19-asu-historie | lookups2 | PASS, 2 steps, 16.9 s | PASS, 2 steps, 11.6 s |
| h19-athens-istoriko | lookups2 | PASS, 12 steps, 286.1 s | fail, 20 steps, 82.3 s |
| h19-hacettepe-tarihce | lookups2 | PASS, 5 steps, 63 s | PASS, 6 steps, 24.2 s |
| h19-israel-academy | lookups2 | PASS, 8 steps, 124.5 s | PASS, 3 steps, 20.4 s |
| h19-kebunraya-tentang | lookups2 | PASS, 2 steps, 13.4 s | PASS, 12 steps, 44.8 s |
| h19-krita-history | lookups2 | PASS, 2 steps, 12.2 s | PASS, 2 steps, 9.3 s |
| h19-kyujanggak-history | lookups2 | PASS, 6 steps, 62.9 s | PASS, 3 steps, 18.3 s |
| h19-lindahall-story | lookups2 | PASS, 2 steps, 18.5 s | PASS, 3 steps, 11.9 s |
| h19-lki-istorija | lookups2 | PASS, 7 steps, 58.1 s | PASS, 3 steps, 20.7 s |
| h19-ncl-history | lookups2 | PASS, 3 steps, 63.2 s | PASS, 2 steps, 16.4 s |
| h19-octave-about | lookups2 | PASS, 2 steps, 12.9 s | PASS, 2 steps, 8.3 s |
| h19-orst-history | lookups2 | PASS, 2 steps, 37.1 s | PASS, 7 steps, 35 s |
| h19-roe-history | lookups2 | PASS, 2 steps, 15.2 s | PASS, 2 steps, 10.5 s |
| h19-rss-history | lookups2 | PASS, 5 steps, 40.7 s | PASS, 3 steps, 13.8 s |
| h19-sbcl-history | lookups2 | fail, 3 steps, 10.6 s | PASS, 2 steps, 20.2 s |
| h19-ursa-historia | lookups2 | PASS, 2 steps, 19.9 s | PASS, 17 steps, 65.9 s |
| h19-weechat-history | lookups2 | PASS, 2 steps, 18 s | PASS, 2 steps, 8.2 s |
| h24-ark-select | widgets1 | PASS, 2 steps, 30.5 s | fail, 20 steps, 100.8 s |
| h24-coreui-multiselect | widgets1 | PASS, 5 steps, 68.2 s | PASS, 11 steps, 33.3 s |
| h24-magicsuggest | widgets1 | PASS, 2 steps, 49.7 s | PASS, 16 steps, 59.9 s |
| h24-mantine-multiselect | widgets1 | PASS, 3 steps, 37.9 s | fail, 8 steps, 62.7 s |
| h24-modernize-select2 | widgets1 | PASS, 3 steps, 31.4 s | PASS, 10 steps, 41.8 s |
| h24-multiple-select | widgets1 | PASS, 2 steps, 11.9 s | PASS, 5 steps, 15.8 s |
| h24-naive-select | widgets1 | fail, 20 steps, 212.1 s | PASS, 7 steps, 22.8 s |
| h24-primeng-multiselect | widgets1 | PASS, 11 steps, 152.6 s | PASS, 9 steps, 26.9 s |
| h24-shoelace-select | widgets1 | PASS, 2 steps, 25.9 s | PASS, 14 steps, 53.6 s |
| h24-softui-choices | widgets1 | PASS, 19 steps, 106.3 s | PASS, 4 steps, 11.4 s |
| h24-tailadmin-alpine | widgets1 | PASS, 3 steps, 25 s | PASS, 11 steps, 48.7 s |
| h24-virtual-select | widgets1 | PASS, 2 steps, 33.4 s | PASS, 7 steps, 21.4 s |
| h26-bits-select | widgets2 | PASS, 3 steps, 63.3 s | PASS, 12 steps, 64.6 s |
| h26-devextreme-tagbox | widgets2 | fail, 20 steps, 195.5 s | PASS, 9 steps, 28.3 s |
| h26-ember-power-select | widgets2 | PASS, 12 steps, 276.1 s | PASS, 11 steps, 25.6 s |
| h26-jsuites-dropdown | widgets2 | fail, 16 steps, 472.3 s | PASS, 6 steps, 15.4 s |
| h26-melt-select | widgets2 | PASS, 3 steps, 41.2 s | PASS, 8 steps, 21.1 s |
| h26-oruga-taginput | widgets2 | fail, 16 steps, 68.5 s | fail, 8 steps, 30.3 s |
| h26-preline-select | widgets2 | fail, 17 steps, 160 s | PASS, 13 steps, 95.3 s |
| h26-smart-dropdownlist | widgets2 | PASS, 3 steps, 75.5 s | PASS, 18 steps, 71.4 s |
| h26-taggle-tags | widgets2 | fail, 20 steps, 345.3 s | PASS, 9 steps, 47.4 s |
| h26-tagin-tags | widgets2 | PASS, 2 steps, 134.1 s | fail, 3 steps, 11.2 s |
| h26-taiga-select | widgets2 | PASS, 3 steps, 35.1 s | PASS, 6 steps, 36.1 s |
| h26-wijmo-combobox | widgets2 | PASS, 7 steps, 72 s | PASS, 5 steps, 53 s |
| h30-baseui-select | widgets3 | fail, 3 steps, 99.6 s | PASS, 7 steps, 33.8 s |
| h30-framework7-smartselect | widgets3 | PASS, 4 steps, 24.5 s | PASS, 11 steps, 32.5 s |
| h30-ix-select | widgets3 | fail, 20 steps, 150.8 s | fail, 8 steps, 44.3 s |
| h30-jquery-multiselect | widgets3 | PASS, 2 steps, 18 s | PASS, 6 steps, 17 s |
| h30-lion-combobox | widgets3 | fail, 20 steps, 48.5 s | fail, 20 steps, 64.2 s |
| h30-material-select | widgets3 | PASS, 16 steps, 75.2 s | PASS, 8 steps, 26.3 s |
| **h30-multiselect-dropdown** | widgets3 | PASS, 2 steps, 8.2 s | PASS, 8 steps, 53 s |
| h30-porsche-multiselect | widgets3 | fail, 2 steps, 25.2 s | PASS, 11 steps, 61.6 s |
| h30-qooxdoo-selectbox | widgets3 | PASS, 4 steps, 19.2 s | PASS, 6 steps, 45.2 s |
| h30-react-widgets | widgets3 | PASS, 2 steps, 38.9 s | PASS, 10 steps, 27.2 s |
| h30-salt-dropdown | widgets3 | PASS, 3 steps, 32.7 s | PASS, 9 steps, 23.4 s |
| h31-atlaskit-select | widgets4 | PASS, 2 steps, 41.1 s | PASS, 15 steps, 56.2 s |
| h31-calcite-combobox | widgets4 | fail, 12 steps, 86.9 s | PASS, 7 steps, 36.7 s |
| h31-dojo-filteringselect | widgets4 | fail, 10 steps, 48.3 s | PASS, 15 steps, 79.6 s |
| h31-flowbite-svelte-multiselect | widgets4 | PASS, 2 steps, 22.4 s | PASS, 6 steps, 19.2 s |
| h31-gravity-select | widgets4 | PASS, 2 steps, 42.9 s | PASS, 9 steps, 54.7 s |
| h31-redhat-select | widgets4 | PASS, 3 steps, 26.4 s | PASS, 8 steps, 53 s |
| h31-select-picker | widgets4 | fail, 5 steps, 23.2 s | PASS, 15 steps, 45.3 s |
| h31-spectrum-picker | widgets4 | fail, 20 steps, 95.3 s | fail, 12 steps, 46.8 s |
| h31-tail-select | widgets4 | PASS, 2 steps, 88 s | fail, 13 steps, 41.4 s |
| h31-vanillaselectbox | widgets4 | PASS, 2 steps, 19.7 s | fail, 20 steps, 92 s |

`h30-multiselect-dropdown` shows the form layer at its best: the local agent sets both multiselects by code in 2 steps (8.2 s), while the cloud model clicks through the lists itself in 8 steps (53 s).

## The adv lineage on the kept suites

Each `q35-adv*` config, latest run per kept task it ran. The configs ran different subsets, so the rows are not directly comparable.

| Config | Tasks | Pass | Median steps | Median s |
|---|---:|---:|---:|---:|
| q35-adv23 | 20 | 15 | 2 | 32.2 |
| q35-adv25 (`best`) | 85 | 64 | 3 | 40.7 |
| q35-adv26 | 12 | 6 | 9 | 128.4 |
| q35-adv28 | 24 | 13 | 5.5 | 69.6 |
| q35-adv29 | 24 | 4 | 14.5 | 95.2 |
| q35-adv30 | 15 | 10 | 3 | 73.6 |
