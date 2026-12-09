#!/usr/bin/env Rscript
# Аналіз EVS/WVS для Німеччини. Мікродані зберігаються поза репозиторієм.

packages <- c("haven", "dplyr", "tidyr", "ggplot2", "readr", "jsonlite", "tibble", "tidyselect")
missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) stop("Встановіть пакети з CRAN: install.packages(c(",
  paste(sprintf('"%s"', missing), collapse = ", "), ")).", call. = FALSE)
args <- commandArgs(trailingOnly = TRUE)
arg <- function(flag) {
  i <- match(flag, args)
  if (is.na(i) || i == length(args)) stop("Не вказано аргумент ", flag, call. = FALSE)
  args[[i + 1L]]
}
evs_path <- arg("--evs"); wvs_path <- arg("--wvs"); out_dir <- arg("--out")
if (!file.exists(evs_path)) stop("Не знайдено файл EVS: ", evs_path, call. = FALSE)
if (!file.exists(wvs_path)) stop("Не знайдено файл WVS: ", wvs_path, call. = FALSE)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

country_code <- 276; target_year <- 2036
labels <- c(
  believing = "Віра: вважає себе релігійною людиною",
  belonging = "Належність: має релігійну конфесію",
  practice = "Практика: відвідує служби щонайменше щомісяця"
)
metrics <- names(labels)
columns <- c("S003", "S020", "X003", "S017", "F034", "F025", "F028")

read_country <- function(path, source) {
  haven::read_sav(path, user_na = FALSE, encoding = "windows-1252",
                  col_select = tidyselect::all_of(columns)) |>
    dplyr::mutate(dplyr::across(dplyr::all_of(columns), as.numeric)) |>
    dplyr::filter(.data$S003 == country_code) |>
    dplyr::mutate(
      source = source, year = .data$S020,
      weight = dplyr::if_else(.data$S017 > 0, .data$S017, NA_real_),
      age = dplyr::if_else(dplyr::between(.data$X003, 15, 110), .data$X003, NA_real_),
      cohort = floor((.data$year - .data$age) / 10) * 10,
      believing = dplyr::case_when(.data$F034 == 1 ~ 1, .data$F034 %in% c(2, 3) ~ 0, TRUE ~ NA_real_),
      belonging = dplyr::case_when(.data$F025 == 0 ~ 0, dplyr::between(.data$F025, 1, 9) ~ 1, TRUE ~ NA_real_),
      practice = dplyr::case_when(dplyr::between(.data$F028, 1, 3) ~ 1,
                                  dplyr::between(.data$F028, 4, 8) ~ 0, TRUE ~ NA_real_)
    )
}

summarise_rates <- function(df, groups) {
  df |>
    tidyr::pivot_longer(cols = dplyr::all_of(metrics), names_to = "metric", values_to = "value") |>
    dplyr::group_by(dplyr::across(dplyr::all_of(groups)), .data$metric) |>
    dplyr::summarise(
      share = {ok <- !is.na(.data$value) & !is.na(.data$weight) & .data$weight > 0;
               if (!any(ok)) NA_real_ else stats::weighted.mean(.data$value[ok], .data$weight[ok])},
      unweighted_share = {ok <- !is.na(.data$value) & !is.na(.data$weight) & .data$weight > 0;
                          if (!any(ok)) NA_real_ else mean(.data$value[ok])},
      n = sum(!is.na(.data$value) & !is.na(.data$weight) & .data$weight > 0),
      .groups = "drop"
    ) |>
    dplyr::mutate(measure = unname(labels[.data$metric]))
}
clip <- function(x) pmin(1, pmax(0, as.numeric(x)))
forecast <- function(df) {
  if (nrow(df) < 3L) stop("Для прогнозу потрібно щонайменше три хвилі.", call. = FALSE)
  fit <- stats::lm(share ~ year, data = df)
  p <- stats::predict(fit, newdata = data.frame(year = target_year), interval = "prediction", level = .90)
  tibble::tibble(estimate = clip(p[1, "fit"]), lower = clip(p[1, "lwr"]),
                 upper = clip(p[1, "upr"]), slope = unname(stats::coef(fit)[["year"]]), waves = nrow(df))
}
write_csv <- function(df, name) readr::write_excel_csv(df, file.path(out_dir, name), na = "")

evs <- read_country(evs_path, "EVS")
wvs <- read_country(wvs_path, "WVS")
data <- dplyr::bind_rows(evs, wvs)
if (!nrow(data)) stop("У файлах не знайдено Німеччину (код 276).", call. = FALSE)
wave <- summarise_rates(data, c("source", "year")) |>
  dplyr::arrange(.data$year, .data$source)
cohort <- summarise_rates(dplyr::filter(data, !is.na(.data$cohort)), c("source", "year", "cohort")) |>
  dplyr::arrange(.data$year, .data$source, .data$cohort)
write_csv(wave |> dplyr::transmute(джерело=.data$source, рік=.data$year, вимір=.data$measure,
  код_виміру=.data$metric, частка=.data$share, частка_незважена=.data$unweighted_share, n=.data$n),
  "оцінки_за_хвилями.csv")
write_csv(cohort |> dplyr::transmute(джерело=.data$source, рік=.data$year, когорта=.data$cohort,
  вимір=.data$measure, код_виміру=.data$metric, частка=.data$share,
  частка_незважена=.data$unweighted_share, n=.data$n), "оцінки_за_когортами.csv")

fc_rows <- list(); src_rows <- list(); back_rows <- list()
for (metric in metrics) {
  key <- metric
  s <- dplyr::filter(wave, .data$metric == key) |> dplyr::arrange(.data$year, .data$source)
  fc <- forecast(s) |> dplyr::mutate(metric = key, measure = unname(labels[[key]]))
  by_src <- lapply(split(s, s$source), forecast)
  src <- dplyr::bind_rows(by_src, .id = "source") |>
    dplyr::mutate(metric = key, measure = unname(labels[[key]]))
  fc$lower <- min(src$lower); fc$upper <- max(src$upper)
  fc$range_note <- "охоплює 90% інтервали EVS і WVS окремо; не є єдиним 90% інтервалом"
  fc_rows[[metric]] <- fc; src_rows[[metric]] <- src
  test <- s[nrow(s), , drop = FALSE]; train <- s[-nrow(s), , drop = FALSE]
  m <- stats::lm(share ~ year, data = train)
  pred <- clip(stats::predict(m, newdata = test))
  back_rows[[metric]] <- tibble::tibble(рік=as.integer(test$year), вимір=unname(labels[[metric]]),
    фактично=test$share, прогноз=pred, похибка_пп=(pred-test$share)*100, джерело_перевірки=test$source)
}
fc <- dplyr::bind_rows(fc_rows); src_fc <- dplyr::bind_rows(src_rows); back <- dplyr::bind_rows(back_rows)
write_csv(fc |> dplyr::transmute(вимір=.data$measure, оцінка=.data$estimate, нижня_межа=.data$lower,
  верхня_межа=.data$upper, нахил_за_рік=.data$slope, кількість_хвиль=.data$waves,
  пояснення_діапазону=.data$range_note), "прогноз_2036.csv")
write_csv(src_fc |> dplyr::transmute(джерело=.data$source, вимір=.data$measure, оцінка=.data$estimate,
  нижня_межа=.data$lower, верхня_межа=.data$upper, нахил_за_рік=.data$slope,
  кількість_хвиль=.data$waves), "перевірка_чутливості_за_джерелом.csv")
write_csv(back, "перевірка_на_минулій_хвилі.csv")

latest <- wave |> dplyr::group_by(.data$metric) |>
  dplyr::slice_max(order_by=.data$year, n=1, with_ties=FALSE) |> dplyr::ungroup()
plot_df <- dplyr::left_join(fc, latest, by=c("metric", "measure"), suffix=c("", "_latest"))
chart <- ggplot2::ggplot(wave, ggplot2::aes(.data$year, .data$share*100, colour=.data$measure)) +
  ggplot2::geom_point(size=2.4) +
  ggplot2::geom_segment(data=plot_df, ggplot2::aes(x=.data$year,xend=target_year,
    y=.data$share*100,yend=.data$estimate*100,colour=.data$measure),
    inherit.aes=FALSE, linetype="dashed", alpha=.6) +
  ggplot2::geom_errorbar(data=plot_df, ggplot2::aes(x=target_year,ymin=.data$lower*100,
    ymax=.data$upper*100,colour=.data$measure), inherit.aes=FALSE,width=.45) +
  ggplot2::geom_point(data=plot_df, ggplot2::aes(x=target_year,y=.data$estimate*100,
    colour=.data$measure), inherit.aes=FALSE,shape=18,size=3) +
  ggplot2::scale_y_continuous(limits=c(0,100),breaks=seq(0,100,20)) +
  ggplot2::scale_x_continuous(breaks=seq(1980,2040,10),limits=c(1979,2038)) +
  ggplot2::labs(title="Релігійність у Німеччині: опитування та оцінки на 2036 рік",
    subtitle="Хвилі EVS і WVS показані окремо; діапазон охоплює прогнози обох джерел",
    x="Рік опитування",y="Частка респондентів, %",colour=NULL) +
  ggplot2::theme_minimal(base_size=12) + ggplot2::theme(legend.position="bottom")
ggplot2::ggsave(file.path(out_dir,"релігійність_німеччина_2036.png"),chart,width=10,height=5.7,dpi=180)

pct <- function(x) sprintf("%.1f%%",100*x)
val <- function(df, metric, column) df[[column]][match(metric,df$metric)]
max_error <- max(abs(back$похибка_пп),na.rm=TRUE)
f <- metrics[[1]]; b <- metrics[[2]]; p <- metrics[[3]]
scenario <- c(
  "# Релігія в Німеччині у 2036 році: віра, належність і практика", "",
  "## Сценарій для широкої аудиторії", "",
  sprintf("Опитування EVS і WVS показують різні сторони релігійності: самоопис віруючої людини, конфесійну належність і регулярне відвідування богослужінь. За найновішою хвилею оцінки становлять відповідно **%s**, **%s** і **%s**. Це зважені частки відповідей, а не підрахунок членства за реєстрами релігійних організацій.",
    pct(val(latest,f,"share")),pct(val(latest,b,"share")),pct(val(latest,p,"share"))),
  "",
  sprintf("Лінійна екстраполяція дев'яти хвиль до 2036 року дає центральні оцінки: віра — **%s** (сценарний діапазон %s–%s); належність — **%s** (%s–%s); щомісячна практика — **%s** (%s–%s). Діапазон охоплює окремі 90%% прогнозні інтервали EVS і WVS, обрізані до 0–100%%; це не єдиний інтервал із 90%% імовірністю.",
    pct(val(fc,f,"estimate")),pct(val(fc,f,"lower")),pct(val(fc,f,"upper")),
    pct(val(fc,b,"estimate")),pct(val(fc,b,"lower")),pct(val(fc,b,"upper")),
    pct(val(fc,p,"estimate")),pct(val(fc,p,"lower")),pct(val(fc,p,"upper"))),
  "",
  "Когортні таблиці порівнюють людей різних років народження у хвилях, проведених у різний час. Молодші когорти можуть рідше називати себе релігійними або відвідувати служби, але хвилі є повторними поперечними опитуваннями, а не спостереженням за тими самими людьми. Вік, історичний момент, міграція та склад вибірки також можуть пояснювати відмінності.",
  "",
  "Єдиного напряму змін дані не підтверджують: показники EVS загалом знижуються, тоді як тренди WVS дають дещо вищі майбутні оцінки. Обережний сценарій — різнорідна картина: регулярна практика менш поширена за самоопис віри й конфесійну належність, а масштаб останніх двох показників залежить від джерела. EVS 1981 року охоплювало лише Західну Німеччину, тож довгий тренд частково змішує зміну територіального охоплення з історичною зміною.",
  "",
  sprintf("У ретроспективній перевірці останньої хвилі WVS найбільша абсолютна похибка становила **%.1f відсоткового пункта**. Одна перевірка не вимірює точність усіх майбутніх сценаріїв. Результат залежить від лінійного тренду, відмінностей між EVS і WVS, формулювань запитань і майбутніх суспільних змін.",max_error),
  "",
  "**Метод:** зважені частки у кожній країно-хвилі; три індикатори аналізувалися окремо; для EVS і WVS побудовано окремі лінійні тренди з 90% прогнозними інтервалами; основний сценарний діапазон охоплює межі обох джерел. Ретропрогноз — прогноз останньої хвилі за попередніми хвилями."
)
writeLines(scenario,file.path(out_dir,"Сценарій_2036.md"),useBytes=TRUE)

audit <- list(
  країна="Німеччина",код_ISO=country_code,файли=list(EVS=basename(evs_path),WVS=basename(wvs_path)),
  респондентів_загалом=nrow(data),кількість_країнохвиль=dplyr::n_distinct(data$source,data$year),
  хвилі=wave |> dplyr::distinct(.data$source,.data$year) |> dplyr::arrange(.data$year,.data$source) |>
    dplyr::transmute(джерело=.data$source,рік=.data$year) |> as.data.frame(),
  коди=list(F034="1=релігійна людина; 2=нерелігійна; 3=переконаний атеїст",
    F025="0=без конфесії; 1–9=конфесійна належність",F028="1–3=щонайменше раз на місяць",
    X003="вік; значення 82+ у хвилі EVS 2017 топ-кодоване",S017="вага; нульові й відсутні ваги виключено"),
  обмеження=c("Вибірки поперечні, а не панельні.",
    "Когорту наближено як рік опитування мінус вік; день народження невідомий.",
    "Хвиля EVS 1981 охоплює лише Західну Німеччину.",
    "Інтервали лінійної регресії не враховують повний дизайн вибірки та зміни формулювань.",
    "Хвилі EVS і WVS не синхронні; джерело кожної збережено.")
)
jsonlite::write_json(audit,file.path(out_dir,"аудит_даних.json"),auto_unbox=TRUE,pretty=TRUE,na="null")
message("Готово. Результати збережено в: ",normalizePath(out_dir,winslash="/",mustWork=FALSE))
