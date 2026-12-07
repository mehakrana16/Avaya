# Failure analysis

Every question where the right evidence was not retrieved in the top-K, or the answer was wrong / not grounded. Use this to write the 'what failed and why' part of your report.


## Config: `baseline` - 4 failing question(s)

### q04: Which days must employees work from the office?
- **Diagnosis:** Ranking miss: the right chunk exists but was not in the top-K results
- **Expected evidence:** ['work from the office on Tuesdays, Wednesdays and Thursdays']
- **Model answer:** I don't know based on the provided documents.  
- **Reference:** Tuesdays, Wednesdays and Thursdays.
- **Top-K retrieved chunks:**
  - `code_of_conduct.txt#1`: days of starting it. Gifts: Employees may not accept gifts worth more than 2,000 rupees from vendors or clients. Confidentiality: Confidential company informati...
  - `onboarding.txt#0`: New Employee Onboarding First Day: On the first day, new hires attend a welcome session at 10 AM led by the HR team in the Orion conference room. Each new hire ...
  - `code_of_conduct.txt#2`: 6:30 PM, Monday to Friday, with a 1-hour lunch break....

### q08: Within how many days must an expense claim be filed, and in which app?
- **Diagnosis:** Ranking miss: the right chunk exists but was not in the top-K results
- **Expected evidence:** ['filed in the ZenPay app within 30 days of the trip']
- **Model answer:** I don't know based on the provided documents.  
- **Reference:** Within 30 days of the trip, in the ZenPay app.
- **Top-K retrieved chunks:**
  - `travel_expenses.txt#2`: Finance Director in addition to the line manager. Late claims submitted after 30 days will be rejected unless approved by the CFO....
  - `it_security.txt#2`: the IT Security team within 3 business days....
  - `it_security.txt#1`: Stolen Devices: A lost or stolen laptop or phone must be reported to the IT Helpdesk within 2 hours of discovery. The helpdesk can be reached at extension 4400 ...

### q09: Who must approve expense claims above 25,000 rupees?
- **Diagnosis:** Chunk-boundary split: the answer sentence is cut across two chunks, so no single chunk holds it
- **Expected evidence:** ['Claims above 25,000 rupees require approval from the Finance Director']
- **Model answer:** Claims above 25,000 rupees require approval from the manager.  
- **Reference:** The Finance Director, in addition to the line manager.
- **Top-K retrieved chunks:**
  - `remote_work.txt#1`: Allowance: A one-time home office allowance of 15,000 rupees is provided to every employee after completing 6 months of service. Internet Reimbursement: The com...
  - `travel_expenses.txt#1`: cities. Hotel Limits: Hotel stays are capped at 6,000 rupees per night in metro cities and 4,000 rupees per night elsewhere. Reimbursement Process: Expense clai...
  - `performance_growth.txt#2`: which must be pre-approved by the manager....

### q17: How much is the employee referral bonus and when is it paid?
- **Diagnosis:** Chunk-boundary split: the answer sentence is cut across two chunks, so no single chunk holds it
- **Expected evidence:** ['referral bonus of 30,000 rupees, paid after the new hire completes 3 months']
- **Model answer:** The employee referral bonus is 30,000 rupees and is paid after the referred candidate gets hired.  
- **Reference:** 30,000 rupees, paid after the new hire completes 3 months.
- **Top-K retrieved chunks:**
  - `benefits.txt#1`: percent of basic salary to the employee's provident fund. Wellness Program: Employees get a free annual health check-up and a subsidised gym membership of up to...
  - `remote_work.txt#1`: Allowance: A one-time home office allowance of 15,000 rupees is provided to every employee after completing 6 months of service. Internet Reimbursement: The com...
  - `performance_growth.txt#0`: Performance and Growth Performance Reviews: Zentara conducts performance reviews twice a year, in June and December. Ratings are given on a scale of 1 to 5, whe...


## Config: `overlap_chunks` - 0 failing question(s)


## Config: `hybrid` - 0 failing question(s)


## Config: `hybrid_rerank` - 0 failing question(s)
