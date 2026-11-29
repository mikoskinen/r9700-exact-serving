# DeepSeek: dev1129-yhdistelmäkuva -- asentajan ohje (29.11.2026)

Kuva: tiedosto `kit/TAG` = `radiance-local:ds41-dev1129-all-b8b99d07-a496ed43-8f2ac486` (READY-FINAL 29.11.: PRB FINAL 8a183112 on
jo tässä kuvassa, joten kierros 1:n kuva on lopullinen). Kaikki komennot ajetaan TYÖASEMALTA hakemistosta `~/gpu/ds41/tp8/dev1129/all/kit`.
Kuvan sisältö on molemmilla solmuilla sama tiedostopuu: bin/radiance 7d3403c3, libr4d.so 197749b3, deepseek41.so 05cda91b (+ provenance).
Kerrokset eroavat: gpu03 = yksi kerros `ds41-dev-kvix-b9edb704`:n päällä (ctx, 422 kerrosta, image id da3d48a8); gpu02 = yksi kerros
`ds41-dev-ars-6fdcc290`:n päällä (ctx-ars = samat kolme tiedostoa + kvix:n 7 provenance-tekstiä, 441 kerrosta, image id ad8129c5),
koska gpu02:n overlayfs ottaa enintään 441 kerrosta ja kvix on siellä jo 441. Ars + kvix:n kerros (tp8/kvix/ctx: samat 7 tekstiä,
md5:t samat) + tämä kerros = ars + ctx-ars tiedosto tiedostolta. Sisältö ja isäntätestit: `../STATE.md`.

Säännöt: ei `sweep.stop`-komentoa (se käynnistää tuotannon); ei tehorajojen, jännitteiden, puhaltimien eikä isäntäasetusten
muutoksia; jokainen ajo ensin `DRYRUN=1`:llä. Pysäytys: pari `ssh gpu02 touch ~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/RUN/cmd/END`,
kolme vaihetta `bash p3k/p3k-down.sh NAME`, TP8 pysähtyy itse solujen jälkeen.

## 0. Ennen ensimmäistä ajoa (koneet vapaat)

```
bash dryrun-all.sh                      # kaikki sisäänkäynnit read-only; viimeinen rivi DRYRUN-ALL PASS (dry/dryrun-all.out)
bash ship-all.sh gpu03                  # gpu03 ensin; ~221 MB ctx, zstd, 20 MB/s, yksi virta (TEHTY 29.11. 19:12, 422 kerrosta)
A=~/gpu/ds41/tp8/dev1129/all; CTX=$A/image/ctx-ars BASE=radiance-local:ds41-dev-ars-6fdcc290 MD5=$A/image/ctx-ars.md5 \
  bash ship-all.sh gpu02                # gpu02 VAIN ctx-ars-muodossa (441 kerroksen raja; TEHTY 29.11. 19:18, 441 kerrosta)
# ship tarkistaa: ctx = MD5-lista, Dockerfile FROM BASE, pohja olemassa, tagi ei vielä, >= 3 GB vapaana; jos tagi on jo: REFUSED (oikein)
bash capnow.sh gpu02; bash capnow.sh gpu03   # read-only: tehoraja (W) ja VDDGFX-offset (mV) nyt; 29.11. 18:04 molemmat 300 W / 0 mV
```
Ship tulostaa lopuksi `readback OK (7d3403c3 197749b3 05cda91b)`; muuten se pysähtyy ja kertoo syyn.

## Teho: ajetaan sillä rajalla joka korteilla on

Kitti ei koskaan aseta rajaa. Ajot lukevat rajan ja offsetin (capnow.sh, sysfs, read-only) ja välittävät ne solmun harnessille
(`CAPW` / `VOFF`: mx4-lq-run.sh:n ja gs-single.sh:n esitarkistus vaatii silloin `raja == CAPW` oletuksen 210 W sijaan). Eri
rajoilla olevat kortit samassa solmussa = ajo ei käynnisty (MIXED). Viitteet:

| vertailu | viite 210 W / -50 mV:ssa (ajettu niin) | jos kortit ovat muulla rajalla |
|---|---|---|
| pari AgentX c32 (b) | s19-prb0 206.5 out tok/s, 473 req, ITL 93.5 ms, TTFT p50 / p90 1.91 / 16.55 s; s21 189.1 tok/s / 456 req = kohinan leveys | aja ENSIN `B` samalla rajalla; jokainen (b)-start luetaan B:tä vastaan. H:n in-process-haarat vertautuvat omiin r / r2 -haaroihinsa (raja sama) |
| TP8 + MTP gpu03:lla (c) | t8Z3 (TP8, ei spekulaatiota): c1 76.7-87.1, c8 240.3, c32 350.0 tok/s, cold 130k 45.36 s; pari c1 195, c8 461, c32 676 | aja ENSIN `ARM=Z` (= t8Z3:n muoto tällä kuvalla) samalla rajalla, sitten S |
| 12 korttia (a) | omistajan tavoitteet (210 W): c32 1,200 tok/s, cold 130k 22,000 tok/s; parin c32 676 | luvut kirjataan rajan kanssa, tavoitepäätös vasta 210 W -ajosta; identiteetti (a1 / loadid) pätee millä rajalla tahansa |
| identiteetti (kaikki) | s19-prb0:n a1-tekstit (pohjakuvan ohjelma) | sama (bitit eivät riipu rajasta) |

## (c) TP8 + MTP gpu03:n 8 kortilla (ensimmäisenä: vain gpu03 tarvitaan)

Small-raidan kitti (kit/tp8 = small/kit yhdistelmäkuvalla): omistajan harness sellaisenaan (gs-single.sh -> gs-cells.sh ->
mx4-qcell2.sh; md5:t tarkistetaan), env `tp8/env-t8S.sh` = hänen t8Z (TP8, kortit 0-7, host pool 16384 MiB / rank, PRB off, RSA off,
n-gram levyllä, sidecar p30t) + `--draft-coupling on` + TP8:n switch-tiedosto (DROP: ds41_argather, ds41_moe1, draft_lend,
ds41_sphc, ds41_sphc_seg, ds41_sphc_attn). Vaatii gpu03:lla 0 konttia ja >= 300 GiB MemAvailable.
```
DRYRUN=1 ARM=Z bash tp8/small-up.sh t8A-z    # vain jos raja != 210 W / -50 mV: TP8-pohja tällä rajalla (t8Z3:n muoto)
ARM=Z bash tp8/small-up.sh t8A-z ; bash tp8/small-read.sh t8A-z
DRYRUN=1 ARM=S bash tp8/small-up.sh t8A-s
ARM=S bash tp8/small-up.sh t8A-s ; bash tp8/small-read.sh t8A-s     # ~25 min soluja
# valinnaiset: ARM=X (coupling off = DQR-korjaus yksin), TAKE=1 (RADIANCE_DS41_FN4_TAKE_UNDECLARED=1 pudotuslistan sijaan)
```
Luettava (small-read.sh): pluginin rivit `DSpark lever SD: ... declared (... over 8 rank(s))` ja `lever DQR ... NOT declared: a
rank's heads are not a multiple of 16`; ytimen `DFlash/MTP coupled LIVE`; switch-POST HTTP 200; identity.txt: a1b / l32 / a1s / l32s
kukin `0 of 20 answers differ` a1:tä vastaan (sääntö B); 0 `^E `-riviä; solut c1 / c8 / c32 tok/s ja ms / askel vs taulukon viite.
Riski jota työasema ei poista: jokin muu drafterin op 8 päällä / rank voi kieltäytyä vasta käynnissä -> kirjataan virhe, seuraava kierros.

## (b) Pari AgentX 32 vs s19 (gpu02 leader + gpu03 follower)

Ajuri `pair/agx-all.sh RUN FORM` (= prb:n prbagx.sh yleistettynä): yksi pidetty start s19:n muodossa (tp8-s4-kitin mx4-lq-run.sh,
HOLD=1), run1:n neljä POSTia (ref/s19-prb0-run1-posts.txt), sitten haarat in-process (POST + luku takaisin + /reset_prefix_cache +
AgentX-harness c32, DATASET=full, thinking high). Env-tiedostot `pair/env/NODE/env-all-FORM.sh` = solmun s19-env (md5 d6dcec35 /
1fcd45ae = solmujen nykyiset) + raidan oma muutos sana sanalta (`pair/mkenv-all.py`; tarkistettu: identtinen prb:n C2 / L / C / P /
PB -, kvs:n PSR- ja xpf:n XSP-env-tiedostojen kanssa kuvatagia lukuun ottamatta). Ensimmäisellä kerralla `INSTALL=1` kopioi FORMin
env-tiedoston solmujen `~/gpu/ds41/tp8-s4/kit/`-hakemistoon. Joka start ensin:
```
NODEDRY=1 DRYRUN=1 bash pair/agx-all.sh RUN FORM      # read-only; näyttää sanat vs s19, tehon, viitteen, haarat
```
Startit (käynnistysaikaiset asetukset = omat startit; järjestys):

| # | komento | mitä muuttaa vs s19 | haarat (min) | luettava (`bash pair/read-all.sh RUN`) |
|---|---|---|---|---|
| 1 | `INSTALL=1 bash pair/agx-all.sh mxallB B` (vain jos raja != 210 W / -50 mV) | ei mitään: kaikki uudet kytkimet unset | b 20 | a1-tekstit vs s19-prb0: IDENTICAL (pakollinen: yhdistelmälibin 4 gate_up-MXF-kernelin koodi generoituu eri tavalla samasta lähteestä); tok/s = tämän rajan pohja |
| 2 | `INSTALL=1 bash pair/agx-all.sh mxallH H` | xpf_klist 0 ja ds41_wmk 80019 startissa, R4D_MXF_XSP=8, --gpu-headroom-mib 288 molemmissa | ensin identiteetti (cmd/01-id.var: k {"xpf_klist":31}, x {"ds41_wmk":19} -> a1 + loadid32 vs startin a1), sitten r / k / x / kx / r2 á 10 | identiteetti 20 / 20 IDENTICAL; XSP:n 8 rivia `libr4d: lever XSP: card N ...` (4 / solmu); `leader node tapes ... refused` = 0 x- ja kx-haaroissa (muuten haara = VIKA, ei XSP:n nopeus); KEEP: k / x / kx >= +5 % vs (r + r2) / 2 |
| 3 | `INSTALL=1 bash pair/agx-all.sh mxallPSR PSR` | RADIANCE_KVRAM_PSR=1, slotit 3,145,728 -> 1,081,344 | psr 20 | experts ~21.0 vs 19.95 GiB / leader-kortti; kv 2.49 / 2.14 vs 3.60 / 3.25 GiB; `kvram at the stop`: prompt blocks left in place 0, steps past a group's slots 0 (muuten fallback: slotit 1572864 = `pair/mkenv-all.py` + käsin, kvs/STATE 5.) |
| 4 | `INSTALL=1 bash pair/agx-all.sh mxallC2 C2` | RADIANCE_STEP_BT_TOKENS 1M -> 262144 | c2 20 | experts ~20.59 GiB; `the step is refused` 0; `lever SBT at the stop` (trimmaukset / rivit) |
| 5 | `INSTALL=1 bash pair/agx-all.sh mxallL L` | C2 + lane 0 T 131072, lane 1 ei rajaa, pitkät pyynnöt lanelle 1 (LLP) | l 20 | SBT-rivit vain BG-laneille 2 / 3; `lever LLP-H ... over the run` ~20 % pyynnöistä; experts ~+0.46 GiB vs s19 |
| 6 | `INSTALL=1 bash pair/agx-all.sh mxallP P` | RADIANCE_PP_PRB=1 (PLG:n start) | gl, g á 20 | `lever PLG`-rivit; PRB held % / residency / decode_tps (prbcost); memory healthy used / available (s16: 452 / 84 GB) |
| 7 | `INSTALL=1 bash pair/agx-all.sh mxallPB PB` | P + RADIANCE_PP_PRB_KEEP_FROM=20 (PHK) | gl 20 | `lever PHK` (yksiköt / GiB ei pinnattu), memory healthy vs P |
| 8 | `INSTALL=1 bash pair/agx-all.sh mxallC C` (vain jos 4 ja 5 voittavat pohjan) | BT 131072 | c 20 | kuten 4 |

H:n ds41_wmk-arvot: +40000 = DQ64 (s19:n run1-POST 2 asettaa 40019), +80000 = XSP off. Siksi H kirjoittaa POST 2:n arvoksi 120019 ja
haarat ovat r / k = 120019 (XSP off, DQ64 päällä kuten s19) ja x / kx = 40019 (XSP päällä). (xpf:n oma kitti kirjoitti 80019 / 19,
jotka pudottaisivat DQ64:n run1:n POSTien jälkeen -- tämä kitti korjaa sen.) Valinnainen ennen H:ta (~3 korttiminuuttia / solmu,
pohjakuvalla, read-only): `bash ~/gpu/ds41/tp8/dev1129/xpf/kit/run-xkpbench.sh gpu03` ja `... gpu02`; jos mikään W ei saavuta DMA:n
nopeutta kortilla ilman suurempaa hidastusta laskentaan (xpf/STATE 15:35 READY 1.), aja H ilman k-haaroja:
`ARMS='r={"xpf_klist":0,"ds41_wmk":120019} x={"xpf_klist":0,"ds41_wmk":40019} r2={"xpf_klist":0,"ds41_wmk":120019}' INSTALL=1 bash pair/agx-all.sh mxallH H`.
Yhdistetty start voittajista myöhemmin: `bash pair/agx-all.sh RUN PSR+L` (env tehdään kutsussa samoista muutoksista).
Pysäytyssääntö: MemAvailable < 40 GiB kummalla tahansa solmulla -> cmd/END (ajuri tekee). Kesto: start ~10 min + haarat (H ~70 min).

## (a) Kolme vaihetta 12 kortilla (gpu02 4 + gpu03 8)

P3K-raidan kitti (kit/p3k = p3k/kit yhdistelmäkuvalla). Vaiheet: 2 = gpu03:n switch-kortit 87:00 8c:00 92:00 95:00 (ROCR uniikki-id:llä),
1 = gpu03:n suorat kortit c4:00 9d:00 48:00 03:00, 0 = leader gpu02 c4:00 83:00 48:00 03:00. `--pp-stages 0-6+35-39/7-13+21-27/14-20+28-34`,
`--pp-peers 10.200.0.2:29517,10.200.0.3:29527,10.200.0.3:29537`, 5 lanea, gpu03:n kaksi vaihetta jakavat shm-renkaan `/dev/shm/p3ring`
(RADIANCE_PP_CHAIN_LINK=shm; up tyhjentää vanhat rengastiedostot), FORM R = s19:n AgentX-env, RSA off kaikilla kolmella vaiheella,
poolit 0 / 384 / 0 MiB / rank (isäntäbudjetti yhdistelmäkuvalla = p3k:n: marginaalit +1.51 / -0.22 / +0.07 GiB; STEP_BT 512k:lla
+1.94 / +0.21 / +0.50). Esitarkistus: 0 konttia molemmilla, gpu03 >= 300 GiB MemAvailable, kuva molemmilla, sidecarit olemassa.
```
DRYRUN=1 bash p3k/p3k-up.sh p3all1      # read-only; 3 docker-riviä (deepseek-s2 / -s1 / deepseek, --pp-rank 2 / 1 / 0, poolit 0 / 384 / 0)
bash p3k/p3k-up.sh p3all1               # vaiheet 2, 1, sitten leader; odottaa /health, POSTaa s19:n switch-tiedoston, kuittaus
bash p3k/p3k-cells.sh p3all1            # a1 / c16 / c32 / loadid32 / a1b / coldit 16k-64k-130k (s19-prb0:n ref-a1 viitteenä)
bash p3k/p3k-read.sh p3all1 all ; bash p3k/p3k-down.sh p3all1
# haarat: EDITS='ALL=RADIANCE_STEP_BT_TOKENS=524288' HPM1=0 (kaikki expertit kortilla kaikilla 12:lla); STAGES=0-6+34-39/7-13+21-26/14-20+27-33 (13 / 13 / 14);
# FORM=S19 vasta kun bash p3k/data-0735.sh on ajettu (gpu03:n sidecar, ~5 GB)
```
Luettava: `stage K of 3 is ready` x 3; `KVIX slot cache agreed at 8388608 tokens on every stage`; S2:n budjetti `the whole expert
plane is resident`; a1 / a1b / loadid32 IDENTICAL vs s19:n viite (sääntö A); gpu03 MemAvailable; c32 vs 1,200 tok/s ja cold 130k vs
22,000 tok/s (210 W -tavoitteet); sitten AgentX 32 -haara (handoverin 2. menetelmä) vs lq350 446.7.

## Kun jokin ei mene

Kirjoita rivi tämän raidan `../STATE.md`:hen (aika, RUN, komento, virherivi) ja jatka seuraavaan kohtaan; älä korjaa koodia solmuilla.
Kuvan poisto tarvittaessa: `ssh NODE docker rmi <TAG>` (vain tämä tagi).
