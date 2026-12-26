"""Learning space: test chooser, notes, formula sheet, quiz, and official data links."""
import streamlit as st

import account
import state

QUIZ = [
    ("A p-value of 0.03 at α = 0.05 means we should:", ["Reject H₀", "Accept H₀", "Collect no more data", "Change α to 0.01"], 0,
     "p ≤ α, so we reject H₀. We never 'accept' H₀; we only fail to reject it."),
    ("The mean of a skewed-right distribution is usually:", ["Greater than the median", "Less than the median", "Equal to the median", "Equal to the mode"], 0,
     "The long right tail pulls the mean above the median."),
    ("If z = −1.5, the value is:", ["1.5 SD below the mean", "1.5 SD above the mean", "1.5 units below the mean", "At the mean"], 0,
     "z measures distance from the mean in standard deviations; the sign gives the direction."),
    ("As the sample size n increases, the standard error of the mean:", ["Decreases", "Increases", "Stays the same", "Becomes negative"], 0,
     "SE = σ/√n, so it shrinks as n grows."),
    ("The Central Limit Theorem says that sample means:", ["Become approximately normal for large n", "Always equal the population mean", "Are always skewed", "Have the same spread as the data"], 0,
     "For large n the distribution of the sample mean is approximately normal, whatever the population shape (with finite variance)."),
    ("Correlation r = 0.9 means:", ["A strong positive linear relationship", "X causes Y", "90% of Y is explained by X", "A weak relationship"], 0,
     "r measures linear association only. The variance explained is r² = 0.81, and correlation is not causation."),
    ("A 95% confidence interval for a mean is best described as:", ["A method that captures the true mean in 95% of repeated samples", "A range containing 95% of the data", "A 95% chance the sample mean is inside", "Always 95% wide"], 0,
     "The 95% describes the long-run success rate of the method."),
    ("Which test compares the means of three or more groups?", ["One-way ANOVA", "Paired t-test", "Z-test for a proportion", "Chi-square goodness of fit"], 0,
     "One-way ANOVA compares several means; follow it with post-hoc comparisons if it is significant."),
]

FORMULAS = [
    ("Mean and sample variance", r"\bar{x}=\frac{\sum x_i}{n},\qquad s^2=\frac{\sum (x_i-\bar{x})^2}{n-1}"),
    ("Z-score", r"z=\frac{x-\mu}{\sigma}"),
    ("Z-test statistic", r"z=\frac{\bar{x}-\mu_0}{\sigma/\sqrt{n}}"),
    ("t-test statistic", r"t=\frac{\bar{x}-\mu_0}{s/\sqrt{n}},\quad df=n-1"),
    ("Confidence interval for a mean", r"\bar{x}\pm t_{\alpha/2,\,n-1}\,\frac{s}{\sqrt{n}}"),
    ("Chi-square statistic", r"\chi^2=\sum\frac{(O-E)^2}{E}"),
    ("One-way ANOVA F", r"F=\frac{MS_{between}}{MS_{within}}"),
    ("Pearson correlation", r"r=\frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum (x_i-\bar{x})^2\sum (y_i-\bar{y})^2}}"),
    ("Simple regression", r"\hat{y}=b_0+b_1x,\quad b_1=\frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sum (x_i-\bar{x})^2}"),
    ("Bayes' theorem", r"P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}"),
]


def guide_page():
    st.subheader("Which test should I use?")
    st.caption("Answer a few questions and get a suggestion.")
    goal = st.radio("What do you want to do?", [
        "Describe my data", "Compare groups", "Test one mean against a value", "Check a relationship", "Work with categories", "Look at data over time"])
    if goal == "Describe my data":
        st.success("Go to **Descriptive statistics** for mean, median, SD, graphs and cleaning.")
    elif goal == "Compare groups":
        groups = st.radio("How many groups?", ["Two", "Three or more"], horizontal=True)
        paired = st.radio("Are the measurements on the same people (before/after)?", ["No, different people", "Yes, same people"], horizontal=True) if groups == "Two" else None
        normal = st.radio("Are the data roughly normal, or is the sample large?", ["Yes", "No or unsure"], horizontal=True)
        if groups == "Three or more":
            st.success("Use **One-way ANOVA**." if normal == "Yes" else "Use **Kruskal-Wallis**.")
        elif paired.startswith("Yes"):
            st.success("Use the **Paired t-test**." if normal == "Yes" else "Use the **Wilcoxon signed-rank test**.")
        else:
            st.success("Use the **Two-sample (Welch) t-test**." if normal == "Yes" else "Use the **Mann-Whitney U test**.")
        st.caption("These are on the **Hypothesis tests on data** page. Use the **Normality check** there if unsure.")
    elif goal == "Test one mean against a value":
        known = st.radio("Is the population standard deviation known?", ["Yes", "No"], horizontal=True)
        st.success("Use the **Z-test**." if known == "Yes" else "Use the **one-sample t-test**.")
        st.caption("Both are on the **Z and t tests** page.")
    elif goal == "Check a relationship":
        kinds = st.radio("Both variables are:", ["Numbers", "Categories", "One number, one category"], horizontal=True)
        if kinds == "Numbers":
            st.success("Use **Correlation** (Pearson or Spearman) and **Regression**.")
        elif kinds == "Categories":
            st.success("Use the **Chi-square test of independence**.")
        else:
            st.success("Compare the number across categories with a **t-test** (2 groups) or **ANOVA** (3 or more).")
    elif goal == "Work with categories":
        st.success("Use a **frequency table and bar chart**. Use **Chi-square goodness of fit** to compare counts with expected proportions.")
    else:
        st.success("Use the **Time series** page: trend, moving average, smoothing, seasonality and autocorrelation.")


def notes_page():
    st.subheader("Notes, formulas and quiz")
    tab1, tab2, tab3 = st.tabs(["My notes", "Formula sheet", "Quiz"])
    with tab1:
        st.session_state["notes"] = st.text_area("Write your notes", st.session_state.get("notes", ""), height=250,
                                                 placeholder="Definitions, formulas, questions...")
        st.download_button("Download notes", st.session_state["notes"].encode("utf-8"), "my_statistics_notes.txt", "text/plain")
        st.caption("Notes stay only in this browser session unless you save them to your account. You can also download them.")
        account.saved_notes_ui(st.session_state["notes"])
    with tab2:
        for title, latex in FORMULAS:
            with st.expander(title):
                st.latex(latex)
    with tab3:
        st.caption("Answer all questions, then check. Your score is not saved.")
        answers = []
        for i, (q, options, correct, why) in enumerate(QUIZ):
            answers.append(st.radio(f"{i + 1}. {q}", options, index=None, key=f"quiz{i}"))
        if st.button("Check my answers", type="primary"):
            score = 0
            for i, (q, options, correct, why) in enumerate(QUIZ):
                if answers[i] == options[correct]:
                    score += 1
                    st.success(f"{i + 1}. Correct. {why}")
                else:
                    st.error(f"{i + 1}. Not quite. Correct answer: **{options[correct]}**. {why}")
            st.session_state["last_score"] = (score, len(QUIZ))
            st.metric("Score", f"{score} / {len(QUIZ)}")
        if "last_score" in st.session_state:
            account.score_ui(*st.session_state["last_score"])


def sources_page():
    st.subheader("🇵🇰 PBS Data Hub")
    st.write("Official Pakistani data, and how to bring it into this app: **find → download → upload → clean → analyse → interpret**.")
    st.warning("A dashboard on a website is not the same as downloadable data. These links open the official sites; "
               "this app cannot pull from the dashboards automatically. Download a CSV or Excel file where one is offered, "
               "then upload it on **Descriptive statistics**.")
    sources = [
        ("💹 Inflation (CPI, SPI, WPI)", "Prices, CPI and inflation over time. Built into this app up to Nov 2026.",
         "Descriptive statistics → PBS data", [("PBS price statistics", "https://www.pbs.gov.pk/content/price-statistics"),
                                                ("Decision Support System for Inflation", "https://www.pbs.gov.pk/node/76")]),
        ("🏠 HIES (income and expenditure)", "Household income, spending and poverty. Microdata is offered mainly as Stata or SPSS files.",
         "Upload .dta (Stata) directly. For SPSS .sav, open it in SPSS and save as Excel.", [("HIES page", "https://www.pbs.gov.pk/hies/"),
                                                                                     ("PBS microdata list", "https://www.pbs.gov.pk/content/microdata")]),
        ("🎓 PSLM (education, health, living standards)", "Social indicators, including a district-level dashboard.",
         "Use the dashboard's download option if there is one, or the microdata.", [("PSLM district dashboard", "https://pslm-sdgs.data.gov.pk/districtlevel"),
                                                                                  ("PSLM 2019-20 microdata", "https://www.pbs.gov.pk/content/pslm-district-level-survey-2019-20-microdata")]),
        ("🌾 Mouza Census (villages and agriculture)", "Village-level facilities and rural statistics (Mouza Census 2020).",
         "Download the Excel or SPSS data from the PBS page.", [("Mouza Census 2020 (PBS)", "https://www.pbs.gov.pk/content/mouza-census-2020"),
                                                              ("Mouza Census dashboard", "http://mc2020.pbos.gov.pk/")]),
        ("🏦 State Bank of Pakistan", "Economic time series: exchange rates, interest rates, money supply and more.",
         "EasyData lets you download series as Excel or CSV.", [("SBP EasyData", "https://easydata.sbp.org.pk/"),
                                                                  ("SBP website", "https://www.sbp.org.pk/")]),
    ]
    for title, what, how, links in sources:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(what)
            st.caption("How to use it here: " + how)
            for col, (label, url) in zip(st.columns(len(links)), links):
                col.link_button(label, url)
    st.markdown("**Example workflow with survey data:** upload → pick income and expenditure columns → mean, median, SD → "
                "compare urban and rural with a t-test → regression → graphs → write your interpretation.")
    st.caption("Large survey files can be too big for the free hosting. If an upload is slow or fails, keep only the columns you need before uploading.")
