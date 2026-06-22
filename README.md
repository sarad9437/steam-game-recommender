# Steam Game Recommender - NextQuest

NextQuest je full-stack sistem za preporuku video igara sa Steam platforme. Projekat kombinuje duboko učenje, kolaborativno filtriranje, cold-start preporuke i web aplikaciju kroz koju korisnik može da dobije personalizovane predloge igara na osnovu omiljenih naslova ili Steam profila.

Projekat je razvijen za predmet iz oblasti dubokog učenja i neuronskih mreža. Struktura dokumentacije prati zahteve za predaju projekta: opis problema, podaci, arhitektura modela, trening, analiza hiperparametara, rezultati evaluacije, diskusija i zaključak.

## Sadržaj

1. [Opis problema](#1-opis-problema)
2. [Podaci](#2-podaci)
3. [Arhitektura modela](#3-arhitektura-modela)
4. [Trening](#4-trening)
5. [Analiza osetljivosti i optimizacija hiperparametara](#5-analiza-osetljivosti-i-optimizacija-hiperparametara)
6. [Rezultati evaluacije](#6-rezultati-evaluacije)
7. [Diskusija](#7-diskusija)
8. [Zaključak](#8-zaključak)
9. [Pokretanje projekta](#9-pokretanje-projekta)
10. [Struktura repozitorijuma](#10-struktura-repozitorijuma)

## 1. Opis problema

Steam katalog sadrži desetine hiljada igara, zbog čega korisnici često teško pronalaze naslove koji odgovaraju njihovom ukusu. Problem je klasičan primer preopterećenja informacijama: korisnik ima veliki broj mogućih izbora, ali nema efikasan način da pronađe relevantne igre.

Cilj projekta je razvoj sistema koji:

- preporučuje igre na osnovu korisničke istorije igranja;
- podržava cold-start scenario kada korisnik nema povezan Steam profil;
- omogućava preporuke na osnovu liste omiljenih igara;
- izbegava vraćanje igara koje korisnik već poseduje ili je već naveo;
- uvodi diversifikaciju preporuka kako lista ne bi sadržala previše slične naslove;
- integriše model dubokog učenja u praktičnu web aplikaciju.

Sistem je podeljen na dva glavna dela:

- Python Flask ML engine, koji učitava PyTorch model i generiše preporuke;
- Java Spring Boot backend, koji obezbeđuje korisnički interfejs, autentifikaciju, istoriju preporuka i komunikaciju sa ML servisom.

## 2. Podaci

### Izvor podataka

Korišćen je Steam skup podataka sa korisničkim interakcijama i metapodacima o igrama. Projekat koristi tri glavna CSV fajla:

| Fajl | Opis |
|---|---|
| `data/recommendations.csv` | Interakcije korisnika i igara, uključujući preporuku i vreme igranja |
| `data/games.csv` | Metapodaci o igrama: naziv, cena, pozitivni odnos ocena, platforme i druge karakteristike |
| `data/users.csv` | Anonimizovani korisnici i njihove biblioteke igara |

Verzija obrađenog skupa podataka zabeležena je u `saved_models/metadata.json`:

| Metrika | Vrednost |
|---|---:|
| Broj korisnika | 50.000 |
| Broj igara | 15.003 |
| Oblik matrice | 50.000 x 15.003 |
| Retkost matrice | 99,94% |
| Dimenzija title embeddinga | 401 |
| Dataset verzija | `8c4f39612c4c522e2127b5c187f40182` |

### Struktura i analiza podataka

Interakcije korisnika i igara formiraju veoma retku matricu korisnik-igra. Vrednosti u matrici nastaju iz informacija o posedovanju, preporuci i vremenu igranja. Pošto većina korisnika poseduje samo mali deo ukupnog kataloga, sparse reprezentacija je neophodna za efikasan trening.

Metapodaci o igrama koriste se za prikaz preporuka u aplikaciji, filtriranje po ceni i pozitivnom odnosu ocena, kao i za cold-start mehanizam preko embeddinga naziva igre.

### Preprocessing

Preprocessing obuhvata sledeće korake:

1. Učitavanje podataka iz `recommendations.csv`, `games.csv` i `users.csv`.
2. Filtriranje i mapiranje `user_id` i `app_id` vrednosti u interne indekse.
3. Konstrukciju sparse matrice korisnik-igra.
4. Normalizaciju korisničkih vektora na jediničnu normu.
5. Izgradnju determinističkih title embeddinga za nazive igara.
6. Čuvanje obrađenih artefakata u `saved_models/`.

Normalizacija korisničkog vektora koristi oblik:

```text
x' = x / max(||x||2, epsilon)
```

Ovim se smanjuje uticaj korisnika sa ekstremno velikim brojem sati igranja i stabilizuje trening modela.

## 3. Arhitektura modela

Glavni model je varijacioni autoenkoder (VAE) implementiran u PyTorch-u. VAE uči latentnu reprezentaciju korisničkog ukusa i zatim rekonstruiše verovatnoće interesa za igre iz kataloga.

### VAE arhitektura

```text
Ulaz:
  korisnički vektor dimenzije 15003

Encoder:
  Linear(15003, 1024)
  LayerNorm
  GELU
  Dropout(0.175)
  ResidualBlock(1024)
  fc_mu: Linear(1024, 256)
  fc_logvar: Linear(1024, 256)

Latentni prostor:
  z dimenzije 256

Decoder:
  Linear/weight tying projekcija ka izlazu
  izlaz dimenzije 15003
```

Ključne komponente:

- **Varijacioni autoenkoder** modeluje distribuciju latentnog korisničkog ukusa kroz `mu` i `logvar`.
- **Reparameterization trick** omogućava treniranje stohastičkog latentnog prostora backpropagation metodom.
- **ResidualBlock** poboljšava protok gradijenata i stabilnost treninga.
- **LayerNorm i GELU** doprinose stabilnijoj optimizaciji.
- **Weight tying** smanjuje broj parametara povezivanjem težina encoder i decoder dela kada je arhitektura simetrična.

### Cold-start modul

Cold-start scenario rešava se projekcijom title embeddinga u VAE latentni prostor:

```text
ColdStartProjection:
  Linear(401, 256)
```

Ako korisnik unese nekoliko omiljenih igara, sistem računa prosečan embedding tih naslova, projektuje ga u latentni prostor i generiše preporuke dekodiranjem tog vektora.

Ako korisnik ne unese nijednu igru, sistem podržava zero-shot režim, gde se kao neutralni početni vektor koristi prosečan title embedding kataloga.

### Ensemble gate

Za cold-start preporuke postoji i ensemble gate koji kombinuje:

- VAE score iz latentnog prostora;
- content-based sličnost između unetih igara i kandidata.

Gate omogućava modelu da balansira kolaborativni signal i sadržajni signal, što je posebno korisno kada korisnik ima mali broj početnih igara.

### MMR diversifikacija

Za raznovrsnije preporuke koristi se Maximum Marginal Relevance (MMR):

```text
MMR(i) = lambda * relevance(i) - (1 - lambda) * max similarity(i, selected)
```

MMR smanjuje verovatnoću da korisnik dobije listu od nekoliko skoro identičnih igara. U praksi to znači da preporuke ostaju relevantne, ali pokrivaju širi spektar žanrova i stilova.

## 4. Trening

Model se trenira nad sparse matricom korisnik-igra. Glavna funkcija gubitka kombinuje rekonstrukcioni gubitak i KL regularizaciju:

```text
Loss = ReconstructionLoss + beta * KL(q(z|x) || N(0, I))
```

Parametri najboljeg treninga:

| Parametar | Vrednost |
|---|---:|
| Optimizator | AdamW |
| Learning rate | 0.000894 |
| Weight decay | 1.8e-05 |
| Batch size | 128 |
| Maksimalan broj epoha | 100 |
| Early stopping patience | 15 |
| Latentna dimenzija | 256 |
| Beta max | 0.012 |
| Anneal epochs | 11 |
| Dropout | 0.175 |
| Gradient clipping | 1.0 |

KL annealing se koristi kako bi se KL komponenta postepeno uvodila u trening. Time se sprečava prerano potiskivanje latentnog prostora i dobija stabilnija rekonstrukcija.

Cold-start projekcija trenira se odvojeno nakon glavnog VAE modela. VAE se tada zamrzava, a trenira se linearni sloj koji mapira title embedding u latentni prostor. Cilj je da projekcija nauči približavanje latentnim reprezentacijama korisnika koji su igrali određene igre.

## 5. Analiza osetljivosti i optimizacija hiperparametara

Za optimizaciju hiperparametara korišćen je Optuna framework. Izvršena su 54 probna pokretanja.

Najbolja konfiguracija:

| Hiperparametar | Izabrana vrednost |
|---|---:|
| `latent_dim` | 256 |
| `hidden_architecture` | standard |
| `dropout_rate` | 0.175 |
| `learning_rate` | 0.000894 |
| `weight_decay` | 1.8e-05 |
| `batch_size` | 128 |
| `beta_max` | 0.012 |
| `anneal_epochs` | 11 |
| `use_weight_tying` | true |

Najbolji validacioni gubitak iz Optuna eksperimenata:

```text
best_val_loss = 2.5088
```

### Ablation studija

Pored optimizacije hiperparametara, urađena je ablation analiza kako bi se procenio doprinos pojedinačnih komponenti.

| Konfiguracija | Srednji val loss | Tumačenje |
|---|---:|---|
| Baseline | 3.1491 | Standardna konfiguracija sa latent dim 256 i weight tying |
| Bez weight tying | 3.6723 | Veći broj parametara i lošiji rezultat |
| Mali latentni prostor | 3.3177 | Latent dim 64 dovodi do slabije reprezentacije |
| Dublja arhitektura | 4.9125 | Složenija arhitektura pogoršava rezultat na retkoj matrici |
| Visok beta | 4.5046 | Prejaka KL regularizacija smanjuje kvalitet rekonstrukcije |

Zaključak ablation analize je da je jednostavnija jednoslojna arhitektura sa većim latentnim prostorom i weight tying pristupom najstabilnija za ovaj skup podataka.

## 6. Rezultati evaluacije

Evaluacija je izvršena na 1.000 korisnika sa temporalnim split pristupom. Model je poređen kroz standardne metrike za recommender sisteme.

| Metrika | @5 | @10 | @20 |
|---|---:|---:|---:|
| Hit Rate | 0.581 | 0.685 | 0.766 |
| NDCG | 0.428 | 0.461 | 0.484 |
| Precision | 0.140 | 0.087 | 0.052 |
| Recall | 0.481 | 0.576 | 0.656 |
| Serendipity | 0.084 | 0.089 | 0.093 |

Dodatna metrika:

```text
Coverage@10 = 0.115
```

Tumačenje rezultata:

- **HitRate@10 = 0.685** znači da se kod 68,5% evaluiranih korisnika bar jedna relevantna igra pojavljuje u prvih 10 preporuka.
- **NDCG@10 = 0.461** pokazuje da relevantne igre nisu samo prisutne, već su relativno dobro rangirane.
- **Recall@10 = 0.576** znači da model pronalazi značajan deo relevantnih igara u top-10 listi.
- **Coverage@10 = 0.115** pokazuje da model ne preporučuje samo mali skup najpopularnijih igara, već pokriva deo šireg kataloga.

Rezultati su sačuvani u:

- `saved_models/evaluation_results.json`
- `saved_models/evaluation_results.png`
- `saved_models/hyperparameter_tuning.png`

### Testovi

Projekat sadrži Python i Java testove.

| Deo sistema | Testovi |
|---|---:|
| ML engine | 118 |
| Backend | 23 |
| Ukupno | 141 |

Brza provera model testova:

```bash
python -m pytest ml-engine/test_model.py -q
```

U trenutnoj proveri ovi testovi prolaze:

```text
34 passed
```

## 7. Diskusija

### Prednosti pristupa

VAE je pogodan za ovaj problem jer može da uči kompaktnu latentnu reprezentaciju korisničkog ukusa iz retke matrice interakcija. U poređenju sa jednostavnim content-based pristupom, model može da nauči skrivene obrasce ponašanja korisnika koji nisu direktno vidljivi iz naziva ili žanra igre.

Cold-start komponenta rešava važan praktičan problem: novi korisnik ne mora odmah da poveže Steam nalog. Dovoljno je da unese nekoliko poznatih igara i sistem može da generiše preporuke.

MMR diversifikacija poboljšava korisničko iskustvo jer sprečava monotone liste preporuka. To je posebno važno kod igara, gde korisnik često želi sličan stil, ali ne nužno deset gotovo istih naslova.

### Ograničenja

Glavna ograničenja projekta su:

- model zavisi od kvaliteta i pokrivenosti Steam skupa podataka;
- title embedding je deterministički i jednostavniji od modernih jezičkih embeddinga;
- cold-start preporuke imaju manje informacija od preporuka zasnovanih na punoj istoriji igranja;
- trening je izveden lokalno, pretežno za CPU okruženje;
- H2 baza je pogodna za lokalnu demonstraciju, ali bi za produkciono okruženje bilo bolje koristiti PostgreSQL ili MySQL;
- evaluacija meri offline kvalitet, dok bi za realan proizvod bila potrebna online evaluacija sa korisnicima.

### Bezbednosni i aplikativni aspekti

Backend uključuje:

- registraciju i login korisnika;
- BCrypt hash lozinki;
- CSRF zaštitu;
- rate limiting;
- istoriju preporuka;
- opciju povezivanja sa Steam nalogom;
- Thymeleaf korisnički interfejs;
- dark/light temu i interaktivne elemente aplikacije.

Ovi elementi nisu centralni deo neuronskog modela, ali pokazuju da je model integrisan u kompletnu aplikaciju, a ne samo izolovan eksperiment.

## 8. Zaključak

Projekat uspešno implementira sistem za preporuku Steam igara zasnovan na varijacionom autoenkoderu. Glavni doprinosi projekta su:

- VAE model za preporuke iz retke matrice korisnik-igra;
- cold-start mehanizam za korisnike bez istorije igranja;
- MMR diversifikacija preporuka;
- Optuna optimizacija hiperparametara;
- ablation analiza ključnih komponenti;
- offline evaluacija standardnim recommender metrikama;
- integracija ML modela u full-stack web aplikaciju.

Rezultati pokazuju da model uspešno uči korisničke obrasce i generiše relevantne preporuke. Projekat takođe ostavlja prostor za dalji rad, naročito u pravcu boljih tekstualnih embeddinga, graf neuronskih mreža i online evaluacije sa stvarnim korisnicima.

## 9. Pokretanje projekta

### Napomena o podacima i modelima

Direktorijumi `data/` i `saved_models/` nisu namenjeni za GitHub repozitorijum jer sadrže velike CSV fajlove, trenirane modele i lokalne artefakte evaluacije. Za reprodukciju projekta potrebno je lokalno obezbediti podatke i istrenirane modele ili ih preuzeti iz eksternog izvora koji je naveden uz predaju projekta.

### Preduslovi

Potrebno je instalirati:

- Python 3.10 ili noviji;
- Java 17;
- Maven ili Maven wrapper iz `backend/`;
- Docker, opciono za pokretanje celog sistema kroz kontejnere.

### Python ML engine

Instalacija zavisnosti:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Pokretanje ML servisa:

```bash
cd ml-engine
python app.py --host 0.0.0.0 --port 5000
```

Provera servisa:

```bash
curl http://localhost:5000/health
```

Trening modela:

```bash
cd ml-engine
python train.py
```

Evaluacija modela:

```bash
cd ml-engine
python evaluate.py
```

### Java Spring Boot backend

Pokretanje backend aplikacije:

```bash
cd backend
mvn spring-boot:run
```

ili preko Maven wrappera:

```bash
cd backend
./mvnw spring-boot:run
```

Na Windows-u:

```bat
cd backend
mvnw.cmd spring-boot:run
```

Aplikacija je dostupna na:

```text
http://localhost:8080
```

### Docker

Pokretanje servisa kroz Docker Compose:

```bash
docker compose up --build
```

Servisi:

| Servis | Port |
|---|---:|
| Backend | 8080 |
| ML engine | 5000 |
| MySQL kontejner | 3306 |

Napomena: lokalna konfiguracija backend-a koristi H2 bazu radi jednostavnijeg pokretanja. Docker Compose uključuje i MySQL servis kao osnovu za proširenje konfiguracije.

### Testiranje

Python testovi:

```bash
python -m pytest ml-engine -q
```

Java testovi:

```bash
cd backend
mvn test
```

## 10. Struktura repozitorijuma

```text
ultimate-steam-rec/
├── backend/                 Spring Boot aplikacija
│   ├── src/main/java/       Kontroleri, servisi, modeli, repozitorijumi
│   ├── src/main/resources/  Thymeleaf templates, statički fajlovi, konfiguracija
│   └── src/test/java/       Backend testovi
├── data/                    CSV podaci
├── ml-engine/               PyTorch/Flask ML servis
│   ├── app.py               REST API za preporuke
│   ├── model.py             VAE, cold-start i MMR logika
│   ├── preprocessing.py     Obrada podataka
│   ├── train.py             Trening modela
│   ├── evaluate.py          Offline evaluacija
│   └── test_*.py            Python testovi
├── notebooks/               Eksplorativna analiza
├── saved_models/            Trenirani modeli i evaluacioni artefakti
├── docker-compose.yml       Pokretanje servisa kroz Docker
├── requirements.txt         Python zavisnosti
└── README.md                Dokumentacija projekta
```

## API pregled

ML engine izlaže sledeće endpoint-e:

| Endpoint | Metod | Opis |
|---|---|---|
| `/health` | GET | Status servisa i učitanog modela |
| `/games` | GET | Lista igara sa paginacijom |
| `/games/by-names` | POST | Dohvatanje metapodataka za zadate nazive |
| `/recommend` | POST | VAE preporuke na osnovu omiljenih igara |
| `/cold-start/recommend` | POST | Cold-start i zero-shot preporuke |
| `/steam/recommend` | POST | Preporuke na osnovu Steam profila |

Primer zahteva:

```bash
curl -X POST http://localhost:5000/recommend \
  -H "Content-Type: application/json" \
  -d "{\"liked_games\": [\"Portal 2\", \"Half-Life 2\", \"Team Fortress 2\"], \"top_k\": 10}"
```

## Dalji rad

Moguća unapređenja:

- zamena determinističkih title embeddinga semantičkim embedding modelom;
- uvođenje graf neuronskih mreža za modelovanje odnosa korisnik-igra i igra-igra;
- dodatna objašnjivost preporuka;
- online evaluacija sa stvarnim korisnicima;
- produkciona baza podataka i potpuniji deployment pipeline;
- inkrementalno ažuriranje modela novim interakcijama.
