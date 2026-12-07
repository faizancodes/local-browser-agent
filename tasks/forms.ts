// Forms (test set 2 in the original run logs): 25 form tasks on ordinary multi-field web forms of the kind people fill every day (contact, booking,
// registration, search filter, survey, settings and checkout-style forms), on live public pages no other suite uses, written without
// looking at how the agent works. The pages are practice forms built for test automation, the form examples of CSS frameworks and form
// libraries, a demo store's search, an archive's advanced search and online calculators and converters. The fields mix text, email and
// phone inputs, native selects (one multiple), radios, checkboxes, date, time and number fields and textareas, with one custom dropdown
// (a Material UI autocomplete in JSON Forms). Each task gives 3-6 values plainly on one page and submits nothing, except on calculators
// and converters, where clicking Calculate only shows a result on the page. Each check reads the real field state off the page (or the
// calculator's visible result), never the answer. Every check was run on the live pages on 2026-11-05 with headless Chromium through
// Playwright: it fails on the untouched page and passes once the values are entered by clicking and typing.
import type { Page } from 'playwright'
import type { Task } from './types.ts'

// the first non-empty answer of fn (run with arg) in any frame of the page whose url contains part ('' for any), the page itself included;
// each frame gets five seconds
const inFrames = async (p: Page, part: string, fn: (arg: string) => string, arg: string) => {
  for (const f of p.frames()) {
    if (part && !f.url().includes(part)) continue
    const v = await Promise.race([f.evaluate(fn, arg).catch(() => ''), new Promise<string>((r) => setTimeout(() => r(''), 5000))])
    if (v) return v
  }
  return ''
}

// what the fields matching css hold (in the first frame whose url contains part that has any), joined with "|": a text field its trimmed
// value, a select the texts of its selected options, a ticked checkbox or radio its value (its id, or "checked", when the value is the
// default "on") and an unticked one nothing; "-" when nothing is held, "" when no field matches
const read = (p: Page, css: string, part = '') => inFrames(p, part, (css) => {
  // (no named inner functions here: tsx would wrap them in a helper the page does not have)
  const es = [...document.querySelectorAll<HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement>(css)]
  if (!es.length) return ''
  return es.flatMap((e) => e.tagName === 'SELECT' ? [...(e as HTMLSelectElement).selectedOptions].map((o) => o.text.trim())
    : (e.type === 'checkbox' || e.type === 'radio') ? ((e as HTMLInputElement).checked ? [e.value !== 'on' ? e.value : (e.id || 'checked')] : [])
    : [e.value.trim()]).join('|') || '-'
}, css)

// the same for the field the first <label> with this text names (ignoring "*", ":" and spacing): the label's own control, else the
// first field in the label's parent
const byLabel = (p: Page, label: string, part = '') => inFrames(p, part, (label) => {
  const l = [...document.querySelectorAll('label')].find((x) => x.innerText.replace(/[*:]/g, '').replace(/\s+/g, ' ').trim() === label)
  const e = (l?.control ?? l?.parentElement?.querySelector('input,select,textarea')) as HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement | null | undefined
  if (!e) return ''
  if (e.tagName === 'SELECT') return [...(e as HTMLSelectElement).selectedOptions].map((o) => o.text.trim()).join('|') || '-'
  if (e.type === 'checkbox' || e.type === 'radio') return (e as HTMLInputElement).checked ? 'checked' : '-'
  return e.value.trim() || '-'
}, label)

// every [css, wanted] pair reads as wanted (through read, or byLabel when lab is set)
const all = async (p: Page, pairs: [string, string][], part = '', lab = false) => {
  for (const [c, w] of pairs) if ((await (lab ? byLabel(p, c, part) : read(p, c, part))) !== w) return false
  return true
}

// the page's visible text, spacing collapsed
const text = (p: Page) => p.evaluate(() => document.body.innerText.replace(/\s+/g, ' ')).catch(() => '')

export const FORMS: Task[] = [
  // ---- practice forms built for test automation ----

  // bonigarcia.dev/selenium-webdriver-java/web-form.html: the "Web form" of the book Hands-On Selenium WebDriver with Java; Text input
  // (my-text), Password, Textarea (my-textarea), Dropdown (select) (my-select: Open this select menu, One, Two, Three), Dropdown (datalist)
  // (my-datalist: San Francisco, New York, Seattle, Los Angeles, Chicago), checkboxes, radios "Checked radio" (ticked) and "Default radio",
  // a color picker, Date picker (my-date, a text field with a pop-up calendar, mm/dd/yyyy) and a range; all empty
  { id: 't2-bonigarcia-web-form', kind: 'form', task: 'On https://bonigarcia.dev/selenium-webdriver-java/web-form.html, fill the web form: Text input "Ada Lovelace", Textarea "Analytical engine notes", Dropdown (select) Three, Dropdown (datalist) Seattle, choose "Default radio", and set the Date picker to 03/15/2026. Do not submit.', start: 'https://bonigarcia.dev/selenium-webdriver-java/web-form.html', sites: ['bonigarcia.dev'], check: (_a, p) =>
    all(p, [['[name=my-text]', 'Ada Lovelace'], ['[name=my-textarea]', 'Analytical engine notes'], ['[name=my-select]', 'Three'], ['[name=my-datalist]', 'Seattle'], ['[name=my-radio]', 'my-radio-2'], ['[name=my-date]', '03/15/2026']]) },

  // httpbin.org/forms/post: httpbin's pizza order form (it posts to httpbin's echo); Customer name, Telephone, E-mail address, Pizza Size
  // radios (Small, Medium, Large), Pizza Toppings checkboxes (Bacon, Extra Cheese, Onion, Mushroom), Preferred delivery time (a time
  // field, 11:00-21:00 in 15 minute steps), Delivery instructions (textarea); all empty
  { id: 't2-httpbin-pizza', kind: 'form', task: 'On https://httpbin.org/forms/post, fill the pizza order: Customer name Maria Lopez, Telephone 555-0142, size Large, toppings Onion and Mushroom, Preferred delivery time 18:30, and Delivery instructions "Ring the side door". Do not submit.', start: 'https://httpbin.org/forms/post', sites: ['httpbin.org'], check: (_a, p) =>
    all(p, [['[name=custname]', 'Maria Lopez'], ['[name=custtel]', '555-0142'], ['[name=size]', 'large'], ['[name=topping]', 'onion|mushroom'], ['[name=delivery]', '18:30'], ['[name=comments]', 'Ring the side door']]) },

  // testsheepnz.github.io/BasicCalculator.html: Test Sheep's Basic Calculator practice page; Build (Prototype, 1-9; Prototype), First
  // number, Second number, Operation (Add, Subtract, Multiply, Divide, Concatenate; Add), Calculate, Answer (numberAnswerField) and an
  // "Integers only" checkbox (integerSelect); empty
  { id: 't2-testsheep-calculator', kind: 'form', task: 'On https://testsheepnz.github.io/BasicCalculator.html, with the Prototype build, enter First number 17 and Second number 5, choose the Divide operation, tick "Integers only" and click Calculate.', start: 'https://testsheepnz.github.io/BasicCalculator.html', sites: ['testsheepnz.github.io'], check: (_a, p) =>
    all(p, [['#selectBuild', 'Prototype'], ['#number1Field', '17'], ['#number2Field', '5'], ['#selectOperationDropdown', 'Divide'], ['#integerSelect', '1'], ['#numberAnswerField', '3']]) },

  // qavbox.github.io/demo/signup/: QAVBox's practice registration form; Full Name (uname), Email, Telephone, Fax No., a file upload,
  // Gender (sgender: Select:, Male, Female, Not Applicable), Years of Experience radios labelled 1-7 and Above 7 (values one ... seven, above
  // seven), Skills checkboxes (ManualTesting, AutomationTesting, TestNG, API, HTML, Java, C#; values manualtesting ... html, java, c#),
  // Automation Tools (a multiple select: Selenium, Cypress, WebdriverIO, Protractor, Jenkins, Docker, Postman ...); all empty
  { id: 't2-qavbox-signup', kind: 'form', task: 'On https://qavbox.github.io/demo/signup/, fill the registration form: Full Name Lee Chen, Email lee.chen@example.com, Gender Female, Years of Experience 3, Skills HTML and Java, and Automation Tools Cypress and Postman. Do not submit.', start: 'https://qavbox.github.io/demo/signup/', sites: ['qavbox.github.io'], check: (_a, p) =>
    all(p, [['[name=uname]', 'Lee Chen'], ['#email', 'lee.chen@example.com'], ['[name=sgender]', 'Female'], ['[name=experience]', 'three'], ['[name=language]', 'html|java'], ['#tools', 'Cypress|Postman']]) },

  // trytestingthis.netlify.app: the Try Testing This practice page; a login box, then "Your Sample Form" with First name (fname), Last name
  // (lname), Gender radios (Male, Female, Other), "Choose an option" (Option, Option 1-3), a multiple select, checkboxes, a datalist, a
  // color, a date field (day), a range, a file, a quantity number field (1-5) and a textarea (prefilled); empty apart from the textarea
  { id: 't2-trytestingthis', kind: 'form', task: 'On https://trytestingthis.netlify.app/, in the sample form enter First name Nora and Last name Field, choose Gender Other, set "Choose an option" to Option 2, set the date to July 4, 2026 and the quantity to 4. Do not submit.', start: 'https://trytestingthis.netlify.app/', sites: ['trytestingthis.netlify.app'], check: (_a, p) =>
    all(p, [['#fname', 'Nora'], ['#lname', 'Field'], ['[name=gender]', 'other'], ['#option', 'Option 2'], ['[name=day]', '2026-07-04'], ['[name=quantity]', '4']]) },

  // www.globalsqa.com/samplepagetest/: GlobalSQA's "Sample Page Test" form; a file upload, Name, Email, Website, Experience (In Years) (0-1,
  // 1-3, 3-5, 5-7, 7-10, 10+; 0-1), Expertise checkboxes (Functional Testing, Automation Testing, Manual Testing), Education radios
  // (Graduate, Post Graduate, Other) and Comment; empty
  { id: 't2-globalsqa-sample', kind: 'form', task: 'On https://www.globalsqa.com/samplepagetest/, fill the sample form: Name Ana Silva, Email ana.silva@example.com, Experience (In Years) 5-7, Expertise Automation Testing and Manual Testing, Education Post Graduate, and Comment "Interested in API testing". Do not submit.', start: 'https://www.globalsqa.com/samplepagetest/', sites: ['www.globalsqa.com', 'globalsqa.com'], check: (_a, p) =>
    all(p, [['[name=g2599-name]', 'Ana Silva'], ['[name=g2599-email]', 'ana.silva@example.com'], ['[name=g2599-experienceinyears]', '5-7'], ['[name="g2599-expertise[]"]', 'Automation Testing|Manual Testing'], ['[name=g2599-education]', 'Post Graduate'], ['[name=g2599-comment]', 'Interested in API testing']]) },

  // www.testmuai.com/selenium-playground/input-form-demo/ (LambdaTest's Selenium Playground, renamed TestMu AI): "Input Form Demo"; Name,
  // Email, Password, Company, Website, Country (every country), City, Address 1, Address 2, State, Zip code, Submit; empty
  { id: 't2-testmu-input-form', kind: 'form', task: 'On https://www.testmuai.com/selenium-playground/input-form-demo/, in the input form enter Name Priya Nair, Email priya@example.com, Company Northwind, Country India, City Pune and Zip code 411001. Do not submit.', start: 'https://www.testmuai.com/selenium-playground/input-form-demo/', sites: ['www.testmuai.com', 'testmuai.com', 'www.lambdatest.com'], check: (_a, p) =>
    all(p, [['#name', 'Priya Nair'], ['#inputEmail4', 'priya@example.com'], ['#company', 'Northwind'], ['select[name=country]', 'India'], ['#inputCity', 'Pune'], ['#inputZip', '411001']]) },

  // blazedemo.com/purchase.php: BlazeDemo's flight purchase page (a practice site); Name, Address, City, State, Zip Code, Card Type (Visa,
  // American Express, Diner's Club; Visa), Credit Card Number, Month, Year, Name on Card, Remember me (checkbox); empty
  { id: 't2-blazedemo-purchase', kind: 'form', task: 'On https://blazedemo.com/purchase.php, fill the passenger details: Name Jordan Blake, City Denver, State Colorado, Zip Code 80202, Card Type American Express, and tick "Remember me". Do not click Purchase Flight.', start: 'https://blazedemo.com/purchase.php', sites: ['blazedemo.com'], check: (_a, p) =>
    all(p, [['#inputName', 'Jordan Blake'], ['#city', 'Denver'], ['#state', 'Colorado'], ['#zipCode', '80202'], ['#cardType', 'American Express'], ['#rememberMe', 'rememberMe']]) },

  // www.hyrtutorials.com/p/basic-controls.html: H Y R Tutorials' "Basic Controls" practice page; First Name, Last Name, Gender radios (Male,
  // ticked; Female), Languages Known checkboxes (English, Hindi, Chinese, Spanish, Latin, French), Email, Password, Register / Clear; and a
  // sidebar contact form
  { id: 't2-hyr-basic-controls', kind: 'form', task: 'On https://www.hyrtutorials.com/p/basic-controls.html, in the registration controls enter First Name Elena and Last Name Rossi, choose Gender Female, tick the languages Spanish and French, and enter Email elena.rossi@example.com. Do not register.', start: 'https://www.hyrtutorials.com/p/basic-controls.html', sites: ['www.hyrtutorials.com', 'hyrtutorials.com'], check: (_a, p) =>
    all(p, [['#firstName', 'Elena'], ['#lastName', 'Rossi'], ['[name=gender]', 'femalerb'], ['[name=language]', 'spanishchbx|frenchchbx'], ['#email', 'elena.rossi@example.com']]) },

  // demo.guru99.com/test/newtours/register.php: Guru99's Mercury Tours registration page; Contact Information (First Name, Last Name,
  // Phone, Email - its field is named userName), Mailing Information (Address, City, State/Province, Postal Code, Country: ALBANIA ...
  // every country in capitals; ALBANIA), User Information (User Name - its field is named email -, Password, Confirm Password); empty
  { id: 't2-guru99-mercury-register', kind: 'form', task: 'On https://demo.guru99.com/test/newtours/register.php, fill the registration form: First Name Tom, Last Name Baker, Phone 555-0110, Email tom.baker@example.com, City Toronto, and Country CANADA. Do not submit.', start: 'https://demo.guru99.com/test/newtours/register.php', sites: ['demo.guru99.com'], check: (_a, p) =>
    all(p, [['[name=firstName]', 'Tom'], ['[name=lastName]', 'Baker'], ['[name=phone]', '555-0110'], ['[name=userName]', 'tom.baker@example.com'], ['[name=city]', 'Toronto'], ['[name=country]', 'CANADA']]) },

  // vinothqaacademy.com/demo-site/: Vinoth QA Academy's "Demo Site - Registration Form"; First Name, Last Name, Gender radios (Male, Female,
  // Other), Course Interested checkboxes (Selenium WebDriver, Java, TestNG, DevOps - ticked, Functional Testing, Others), Address (street,
  // apt, City, State, Zip, Country: every country), Email, Date of Demo (a datepicker, MM/DD/YYYY), Convenient time (HH, MM), Mobile,
  // query, a captcha-like two digits; empty apart from DevOps
  { id: 't2-vinoth-demo-registration', kind: 'form', task: 'On https://vinothqaacademy.com/demo-site/, fill the registration form: First Name Ravi, Last Name Kumar, Gender Male, Course Interested Java only (untick anything else), Country India, and Date of Demo 12/10/2026. Do not submit.', start: 'https://vinothqaacademy.com/demo-site/', sites: ['vinothqaacademy.com'], check: (_a, p) =>
    all(p, [['#vfb-5', 'Ravi'], ['#vfb-7', 'Kumar'], ['[name=vfb-31]', 'Male'], ['[name="vfb-20[]"]', 'Java'], ['#vfb-13-country', 'India'], ['#vfb-18', '12/10/2026']]) },

  // ultimateqa.com/simple-html-elements-for-automation/: Ultimate QA's "Simple HTML Elements For Automation" page; a contact form (Name,
  // Email Address; it emails Ultimate QA), gender radios (Male, Female, Other), checkboxes "I have a bike" and "I have a car", and a select
  // of cars (Volvo, Saab, Opel, Audi; Volvo); empty
  { id: 't2-ultimateqa-simple-elements', kind: 'form', task: 'On https://ultimateqa.com/simple-html-elements-for-automation/, enter Name Chris Park and Email Address chris.park@example.com in the contact form, choose the Female radio, tick "I have a car", and pick Audi in the cars dropdown. Do not submit anything.', start: 'https://ultimateqa.com/simple-html-elements-for-automation/', sites: ['ultimateqa.com', 'www.ultimateqa.com'], check: (_a, p) =>
    all(p, [['#et_pb_contact_name_0', 'Chris Park'], ['#et_pb_contact_email_0', 'chris.park@example.com'], ['[name=gender]', 'female'], ['[name=vehicle]', 'Car'], ['select:not([name])', 'Audi']]) },

  // ---- examples of CSS frameworks and form libraries ----

  // getbootstrap.com/docs/5.3/examples/checkout/: Bootstrap's Checkout example; Billing address (First name, Last name, Username, Email,
  // Address, Address 2, Country: Choose..., United States; State: Choose..., California; Zip), two checkboxes, Payment radios (Credit card,
  // ticked; Debit card; PayPal) and card fields; empty
  { id: 't2-bootstrap-checkout', kind: 'form', task: 'On https://getbootstrap.com/docs/5.3/examples/checkout/, fill the billing address: First name Sam, Last name Rivera, Address "12 Elm Street", Country United States, State California, and choose Debit card as the payment. Do not continue to checkout.', start: 'https://getbootstrap.com/docs/5.3/examples/checkout/', sites: ['getbootstrap.com'], check: (_a, p) =>
    all(p, [['#firstName', 'Sam'], ['#lastName', 'Rivera'], ['#address', '12 Elm Street'], ['#country', 'United States'], ['#state', 'California'], ['[name=paymentMethod]', 'debit']]) },

  // bulma.io/documentation/form/general/: Bulma's form controls docs; the first example is a complete form with labels outside the fields:
  // Name, Username (prefilled "bulma"), Email (prefilled "hello@"), Subject (Select dropdown, With options), Message, a checkbox "I agree
  // to the terms and conditions", radios Yes / No, Submit / Cancel; later examples repeat such fields; a full-screen course advert (#masterclass) opens over the page and has a close button
  { id: 't2-bulma-form', kind: 'form', task: 'On https://bulma.io/documentation/form/general/, in the first example form enter Name Dana Whitfield, change Username to danaw and Email to dana@example.com, set Subject to "With options", tick "I agree to the terms and conditions" and choose Yes. Do not submit.', start: 'https://bulma.io/documentation/form/general/', sites: ['bulma.io'], check: (_a, p) =>
    all(p, [['Name', 'Dana Whitfield'], ['Username', 'danaw'], ['Email', 'dana@example.com'], ['Subject', 'With options'], ['I agree to the terms and conditions', 'checked'], ['Yes', 'checked']], '', true) },

  // parsleyjs.org/doc/examples/simple.html: Parsley's (form validation) simple form demo; Full Name, Email, Preferred Contact Method radios
  // (Email, Phone), Hobbies checkboxes (Skiing, Running, Eating, Sleeping, Reading, Coding; values ski, run, eat, sleep, read, code),
  // Heard about us via (Choose.., Press, Internet, Word of mouth, Other..), Message (20-100 characters), validate; empty
  { id: 't2-parsley-simple', kind: 'form', task: 'On https://parsleyjs.org/doc/examples/simple.html, fill the demo form: Full Name Omar Haddad, Email omar@example.com, Preferred Contact Method Phone, Hobbies Running and Reading, Heard about us via Word of mouth, and Message "Found you through a colleague". Do not validate or submit.', start: 'https://parsleyjs.org/doc/examples/simple.html', sites: ['parsleyjs.org'], check: (_a, p) =>
    all(p, [['[name=fullname]', 'Omar Haddad'], ['[name=email]', 'omar@example.com'], ['[name=contactMethod]', 'Phone'], ['[name="hobbies[]"]', 'run|read'], ['#heard', 'Word of mouth'], ['[name=message]', 'Found you through a colleague']]) },

  // formio.github.io/formio.js/: the Form.io JavaScript SDK's example form; First Name, Last Name, Email, Phone Number (masked), a Survey grid
  // of radios (rows "How would you rate the Form.io platform?", "How was Customer Support?", "Overall Experience?"; columns Excellent, Great,
  // Good, Average, Poor), a signature pad and Submit; empty
  { id: 't2-formio-survey', kind: 'form', task: 'On https://formio.github.io/formio.js/, in the example form enter First Name Kim, Last Name Larsen and Email kim.larsen@example.com, and in the Survey rate the Form.io platform Great, Customer Support Good and Overall Experience Excellent. Do not submit.', start: 'https://formio.github.io/formio.js/', sites: ['formio.github.io'], check: (_a, p) =>
    all(p, [['[name="data[firstName]"]', 'Kim'], ['[name="data[lastName]"]', 'Larsen'], ['[name="data[email]"]', 'kim.larsen@example.com'], ['[name="data[survey][howWouldYouRateTheFormIoPlatform]"]', 'great'], ['[name="data[survey][howWasCustomerSupport]"]', 'good'], ['[name="data[survey][overallExperience]"]', 'excellent']]) },

  // jsonforms.io/examples/basic (/examples/person redirects here): JSON Forms' Basic Example, Material UI renderers; Name (John Doe), Age (34),
  // a vegetarian checkbox, Birth Date (a sectioned date picker), Additional Information: Height, Nationality (an autocomplete dropdown: DE,
  // IT, JP, US, RU, Other), Occupation (free text with suggestions); Height, Nationality and Occupation empty
  { id: 't2-jsonforms-basic', kind: 'form', task: 'On https://jsonforms.io/examples/basic, in the demo form change Name to Maya Patel and Age to 29, enter Height 165, choose Nationality JP from its dropdown, and enter Occupation Engineer. Nothing to submit.', start: 'https://jsonforms.io/examples/basic', sites: ['jsonforms.io'], check: (_a, p) =>
    all(p, [['Name', 'Maya Patel'], ['Age', '29'], ['Height', '165'], ['Nationality', 'JP'], ['Occupation', 'Engineer']], '', true) },

  // rjsf-team.github.io/react-jsonschema-form/: the react-jsonschema-form playground; the "Simple" sample form renders in a srcdoc iframe:
  // First name (Chuck), Last name (Norris), Age of person (75), Bio (Roundhouse kicking ...), Password, Telephone (1-800-KICKASS); the
  // playground's own options (theme, validation ...) sit outside it
  { id: 't2-rjsf-playground', kind: 'form', task: 'On https://rjsf-team.github.io/react-jsonschema-form/, in the sample form replace the values: First name Grace, Last name Hopper, Age of person 85, Bio "Wrote the first compiler", and Telephone 555-0199. Do not submit.', start: 'https://rjsf-team.github.io/react-jsonschema-form/', sites: ['rjsf-team.github.io'], check: (_a, p) =>
    all(p, [['#root_firstName', 'Grace'], ['#root_lastName', 'Hopper'], ['#root_age', '85'], ['#root_bio', 'Wrote the first compiler'], ['#root_telephone', '555-0199']], 'about:srcdoc') },

  // ---- search filters ----

  // archive.org/advancedsearch.php: the Internet Archive's Advanced Search; the first form has rows "Any field / Title / Creator /
  // Description / Collection" (each a contains / does not contain select and a text box), Mediatype (All mediatypes, texts, audio, movies
  // ...), optional fields, Date or date range (YYYY / MM / DD selects, single or between); a second form below returns raw results
  { id: 't2-archive-advanced-search', kind: 'form', task: 'On https://archive.org/advancedsearch.php, in the first advanced search form set Title contains "moby dick", Creator contains "Melville", Mediatype audio, and the date range from year 2005 to year 2015. Do not run the search.', start: 'https://archive.org/advancedsearch.php', sites: ['archive.org'], check: (_a, p) =>
    all(p, [['[name=title_query]', 'moby dick'], ['[name=creator_query]', 'Melville'], ['[name=mediatype_query]', 'audio'], ['[name=date_from_year]', '2005'], ['[name=date_to_year]', '2015']]) },

  // ecommerce-playground.lambdatest.io/index.php?route=product/search: LambdaTest's demo store (OpenCart) search page; "Search Criteria"
  // (keywords), a category select (All Categories, Desktops ... Cameras, MP3 Players), "Search in subcategories" and "Search in product
  // descriptions" checkboxes, Search; filter panels at the side
  { id: 't2-lambdatest-store-search', kind: 'form', task: 'On https://ecommerce-playground.lambdatest.io/index.php?route=product/search, in the Search Criteria form enter the keywords ipod, choose the category MP3 Players, and tick both "Search in subcategories" and "Search in product descriptions". Do not run the search.', start: 'https://ecommerce-playground.lambdatest.io/index.php?route=product/search', sites: ['ecommerce-playground.lambdatest.io'], check: (_a, p) =>
    all(p, [['#input-search', 'ipod'], ['select[name=category_id]', 'MP3 Players'], ['#sub_category', '1'], ['#description', '1']]) },

  // ---- calculators and converters (clicking Calculate only shows a result) ----

  // www.calculator.net/bmi-calculator.html: Calculator.net's BMI Calculator, US Units tab first; Age (25), Gender radios (Male, ticked;
  // Female), Height feet (5) and inches (10), Weight pounds (160), Calculate (reloads the page with the result, e.g. "BMI = 23.0 kg/m2")
  { id: 't2-calculatornet-bmi', kind: 'form', task: 'On https://www.calculator.net/bmi-calculator.html, using US units, enter Age 41, Gender Female, Height 5 feet 6 inches and Weight 150 pounds, then click Calculate.', start: 'https://www.calculator.net/bmi-calculator.html', sites: ['www.calculator.net', 'calculator.net'], check: async (_a, p) =>
    (await all(p, [['#cage', '41'], ['[name=csex]', 'f'], ['#cheightfeet', '5'], ['#cheightinch', '6'], ['#cpound', '150']])) && (await text(p)).includes('BMI = 24.2') },

  // www.timeanddate.com/date/duration.html: timeanddate.com's Date Duration Calculator; Start Date (Month, Day, Year text boxes), End Date
  // (the same), "Include end date in calculation (1 day is added)", Calculate Duration (loads a result page, "Result: N days"); empty
  { id: 't2-timeanddate-duration', kind: 'form', task: 'On https://www.timeanddate.com/date/duration.html, find how many days there are from the start date March 14, 2026 to the end date September 1, 2026, with "Include end date in calculation" ticked: enter both dates, tick it and click Calculate Duration.', start: 'https://www.timeanddate.com/date/duration.html', sites: ['www.timeanddate.com', 'timeanddate.com'], check: async (_a, p) => {
    const t = await text(p)
    return t.includes('172 days') && t.includes('March 14, 2026') && t.includes('September 1, 2026')
  } },

  // www.unitconverters.net/length-converter.html: Unit Converters' Length Converter; From (value), To (filled in as you type), and two
  // unit selects (meter [m], kilometer [km] ... mile [mi] ...; meter and kilometer)
  { id: 't2-unitconverters-length', kind: 'form', task: 'On https://www.unitconverters.net/length-converter.html, convert 26.2 miles to kilometers: enter 26.2 in From, set the From unit to mile and the To unit to kilometer.', start: 'https://www.unitconverters.net/length-converter.html', sites: ['www.unitconverters.net', 'unitconverters.net'], check: async (_a, p) =>
    (await read(p, '#ucfrom')) === '26.2' && (await read(p, '#ucfromunit')).startsWith('mile') && (await read(p, '#uctounit')).startsWith('kilometer [km]') && (await read(p, '#ucto')).startsWith('42.16') },

  // www.thecalculatorsite.com/finance/calculators/loancalculator.php: The Calculator Site's Loan Calculator; Currency radios ($, €, £, ₹, ¥,
  // none; $), Loan amount, Annual Interest rate, Years, Months, Start date (a date field, today), Additional payments with a period (weekly,
  // monthly, quarterly, half-yearly, yearly; monthly), a one-time payment; empty
  { id: 't2-calculatorsite-loan', kind: 'form', task: 'On https://www.thecalculatorsite.com/finance/calculators/loancalculator.php, set the currency to £, Loan amount 15000, Annual Interest rate 6.5, Years 5, Start date 1 March 2027, and the additional payments period to quarterly. Nothing to submit.', start: 'https://www.thecalculatorsite.com/finance/calculators/loancalculator.php', sites: ['www.thecalculatorsite.com', 'thecalculatorsite.com'], check: (_a, p) =>
    all(p, [['[name=currency]', 'pound'], ['#amount', '15000'], ['#percent', '6.5'], ['#years', '5'], ['[name=startdate]', '2027-03-01'], ['#regperiod', 'quarterly']]) },

  // www.calculatorsoup.com/calculators/financial/loan-calculator.php: Calculator Soup's Loan Calculator; Choose a Calculation (Find the
  // Payment Amount ...), Loan Amount $, Interest Rate %, Number of Months, "Show Solution Steps", Calculate (reloads with the answer,
  // "Monthly Payment = $ 460.59"); empty
  { id: 't2-calculatorsoup-loan', kind: 'form', task: 'On https://www.calculatorsoup.com/calculators/financial/loan-calculator.php, find the monthly payment for a Loan Amount of 20000 at an Interest Rate of 5% over 48 months: enter them, tick "Show Solution Steps" and click Calculate.', start: 'https://www.calculatorsoup.com/calculators/financial/loan-calculator.php', sites: ['www.calculatorsoup.com', 'calculatorsoup.com'], check: async (_a, p) =>
    // (the page shows the loan amount back formatted, as 20,000.00)
    Number((await read(p, '#pv')).replace(/,/g, '')) === 20000 && (await all(p, [['#ratepercent', '5'], ['#nper', '48'], ['#steps', 'true']])) && (await text(p)).includes('460.59') },
]
