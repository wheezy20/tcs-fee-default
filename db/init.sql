-- TCS Fee Default Database Initialisation Script


-- Create the database schema
CREATE TABLE IF NOT EXISTS tcs_fee_records (
    student_id                      VARCHAR(20),
    full_name                       VARCHAR(100),
    academic_year                   VARCHAR(10),
    term                            VARCHAR(10),
    level                           VARCHAR(20),
    fee_amount                      INTEGER,
    discount_type                   VARCHAR(30),
    discounted_fee                  NUMERIC(10,2),
    has_ucmas                       VARCHAR(5),
    siblings_enrolled               INTEGER,
    family_code                     VARCHAR(10),
    is_staff_child                  VARCHAR(5),
    post_restructuring              VARCHAR(5),
    amount_paid                     NUMERIC(10,2),
    payment_status                  VARCHAR(20),
    defaulted                       INTEGER,
    term_reopen_date                DATE,
    first_payment_date              DATE,
    first_payment_amount            NUMERIC(10,2),
    final_payment_date              DATE,
    total_payments_made             INTEGER,
    days_to_first_payment           NUMERIC(6,1),
    complied_part_payment_policy    VARCHAR(5),
    complied_final_payment_policy   VARCHAR(5)
);

-- Load the CSV data from the mounted data volume
COPY tcs_fee_records (
    student_id, full_name, academic_year, term, level,
    fee_amount, discount_type, discounted_fee, has_ucmas,
    siblings_enrolled, family_code, is_staff_child, post_restructuring,
    amount_paid, payment_status, defaulted, term_reopen_date,
    first_payment_date, first_payment_amount, final_payment_date,
    total_payments_made, days_to_first_payment,
    complied_part_payment_policy, complied_final_payment_policy
)
FROM '/data/tcs_fee_dataset_anon.csv'
WITH (
    FORMAT csv,
    HEADER true,
    NULL ''
);

-- Confirm how many rows were loaded
DO $$
DECLARE
    row_count INTEGER;
BEGIN
    SELECT COUNT(*) INTO row_count FROM tcs_fee_records;
    RAISE NOTICE 'TCS data loaded successfully: % rows', row_count;
END $$;

-- Create indexes to speed up common queries
CREATE INDEX IF NOT EXISTS idx_defaulted 
    ON tcs_fee_records(defaulted);

CREATE INDEX IF NOT EXISTS idx_academic_year 
    ON tcs_fee_records(academic_year);

CREATE INDEX IF NOT EXISTS idx_student_id 
    ON tcs_fee_records(student_id);

CREATE INDEX IF NOT EXISTS idx_payment_status 
    ON tcs_fee_records(payment_status);

-- Create a summary view for the dashboard
CREATE OR REPLACE VIEW default_summary AS
SELECT
    academic_year,
    term,
    level,
    COUNT(*) AS total_records,
    SUM(defaulted) AS total_defaults,
    ROUND(AVG(defaulted) * 100, 2) AS default_rate_pct,
    ROUND(AVG(fee_amount), 2) AS avg_fee,
    ROUND(AVG(amount_paid), 2) AS avg_amount_paid,
    ROUND(AVG(days_to_first_payment), 1) AS avg_days_to_first_payment
FROM tcs_fee_records
GROUP BY academic_year, term, level
ORDER BY academic_year, term, level;