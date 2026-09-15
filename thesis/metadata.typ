#let format_strane = "iso-b5"         // могуће вредности: iso-b5, a4
#let naslov = "Предвиђање нивоа депресије на основу клиничких интервјуа применом машинског учења"
#let autor = "Веселин Рогановић"

// На енглеском
#let naslov_eng = "Predicting depression severity from clinical interviews using machine learning"
#let autor_eng = "Veselin Roganović"

#let indeks = "SV 36/2022"

// Име и презиме ментора
#let mentor = "Милан Сегединац"
// Звање: редовни професор, ванредни професор, доцент
#let mentor_zvanje = "редовни професор"

#let rukovodilac_programa = "Игор Дејановић"
#let rukovodilac_zvanje = "редовни професор"

// Скинути коментаре са одговарајућих линија
#let studijski_program = "Софтверско инжењерство и информационе технологије"
//#let studijski_program = "Рачунарство и аутоматика"
//#let stepen = "Мастер академске студије"
#let stepen = "Основне академске студије"

#let godina = [#datetime.today().year()]

#let kljucne_reci = "машинско учење, депресија, клинички интервјуи, PHQ-8, E-DAIC, акустичка анализа, текстуална анализа"
#let apstrakt = "Овај рад испитује могућност аутоматске процене тежине депресије из клиничких интервјуа применом машинског учења, користећи аудио записе, транскрипте и PHQ-8 оцене из E-DAIC скупа података. Развијени и упоређени модели показују да текстуални приступи, посебно MPNet модел са механизмом пажње, постижу најбоље резултате, док су акустички модели слабији али информативни. Иако резултати указују на потенцијал оваквог система као помоћног алата, они нису довољно поуздани за самосталну клиничку употребу због ограничења података, шума и субјективности PHQ-8 оцена."

// На енглеском
#let kljucne_reci_eng = "machine learning, depression, clinical interviews, PHQ-8, E-DAIC, acoustic analysis, text analysis"
#let apstrakt_eng = [
     This thesis investigates the possibility of automatically estimating depression severity from clinical interviews using machine learning, based on audio recordings, transcripts, and PHQ-8 scores from the E-DAIC dataset. The developed and compared models show that text-based approaches, especially the MPNet model with an attention mechanism, achieve the best results, while acoustic models are weaker but still informative. Although the results indicate the potential of such a system as an auxiliary tool, they are not reliable enough for standalone clinical use due to dataset limitations, signal noise, and the subjectivity of PHQ-8 scores.
]

#let zadatak = [
     У раду је потребно истражити могућност аутоматске процене нивоа депресије
     на основу клиничких интервјуа применом метода машинског учења. Потребно је
     анализирати доступан скуп података са аудио записима, транскриптима и
     PHQ-8 оценама, а затим дефинисати алгоритме на основу тих података који ће донети прецизне предикције.
     У оквиру рада треба имплементирати и упоредити више приступа, од традиционалних
     алгоритама машинског учења до модела заснованих на дубоком учењу и трансформерима.
     Квалитет развијених модела потребно је оценити на издвојеном тест скупу
     помоћу метрика и упоредити добијене резултате са сродним радовима. Додатно размотрити
     могућности примене, ограничења и правце даљег развоја оваквог система у клиничком контексту.
]

// TODO: Датум одбране и чланове комисије добијате од ментора
#let datum_odbrane = "17.09.2026"
#let komisija_predsednik = "Горан Савић"
#let komisija_predsednik_zvanje = "редовни професор"
#let komisija_clan = "Милан Челиковић"
#let komisija_clan_zvanje = "ванредни професор"

// На енглеском уписати чланове на латиници
#let komisija_predsednik_eng = "Goran Savić"
#let komisija_clan_eng = "Milan Čeliković"
#let mentor_eng = "Milan Segedinac"


// Ово даље углавном не треба мењати.

#let zvanje_eng = (
     "редовни професор": "full professor",
     "ванредни професор": "assoc. professor",
     "доцент": "asist. professor",
)
#let komisija_predsednik_zvanje_eng = zvanje_eng.at(komisija_predsednik_zvanje)
#let komisija_clan_zvanje_eng = zvanje_eng.at(komisija_clan_zvanje)
#let mentor_zvanje_eng = zvanje_eng.at(mentor_zvanje)


#let vrsta_rada = if stepen == "Мастер академске студије" {
    "Дипломски - мастер рад"
} else {
    "Дипломски - бечелор рад"
}

#let vrsta_rada_eng = if stepen == "Мастер академске студије" {
    "Master thesis"
} else {
    "Bachelor thesis"
}

#let oblast = "Електротехничко и рачунарско инжењерство"
#let oblast_eng = "Electrical and Computer Engineering"
#let disciplina = "Примењене рачунарске науке и информатика"
#let disciplina_eng = "Applied computer science and informatics"

#import "funkcije.typ": *
// Поглавља/страна/цитата/табела/слика/графика/прилога
#let fizicki_opis = physical()
