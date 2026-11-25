-- WRDS PostgreSQL CIZ. Run the SELECTs in the entitled WRDS session.
-- Resolve the six candidate ETF tickers to verified PERMNOs before the export.
-- The export roster is deliberately pre-2024 and excludes SPY.
SELECT table_name, column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'crsp'
  AND table_name IN ('dsf_v2', 'stksecurityinfohist', 'stkdistributions', 'stkdelists')
ORDER BY table_name, ordinal_position;

SELECT h.permno, h.ticker, h.cusip, h.securitynm, h.issuernm, h.primaryexch,
       h.secinfostartdt, h.secinfoenddt
FROM crsp.stksecurityinfohist AS h
WHERE h.ticker IN ('IWM', 'EFA', 'EEM', 'IEF', 'TLT', 'GLD')
  AND h.secinfostartdt < DATE '2024-01-01'
  AND COALESCE(h.secinfoenddt, DATE '9999-12-31') >= DATE '2003-01-01'
ORDER BY h.ticker, h.permno, h.secinfostartdt;

-- Permanent IDs below are the nine already audited securities.
-- Append only the independently confirmed non-SPY ETF PERMNOs from discovery.
-- The temporary roster exists only in this session.
CREATE TEMP TABLE h_target_permno (permno integer PRIMARY KEY CHECK (permno > 0 AND permno <> 84398));
INSERT INTO h_target_permno VALUES
    (14593), (86580), (84788), (14542), (90319), (81472), (85442), (61241), (88222);

-- Export 1, daily bars. Keep available CIZ fields, including provenance and diagnostics.
SELECT d.*
FROM crsp.dsf_v2 AS d
JOIN h_target_permno AS p USING (permno)
WHERE d.dlycaldt >= DATE '2003-01-01' AND d.dlycaldt < DATE '2024-01-01'
ORDER BY d.permno, d.dlycaldt;

-- Export 2, effective identity history, with no current-ticker condition.
SELECT h.*
FROM crsp.stksecurityinfohist AS h
JOIN h_target_permno AS p USING (permno)
WHERE h.secinfostartdt < DATE '2024-01-01'
  AND COALESCE(h.secinfoenddt, DATE '9999-12-31') >= DATE '2003-01-01'
ORDER BY h.permno, h.secinfostartdt;

-- Export 3, separate event components. Preserve all sequence numbers.
SELECT x.*
FROM crsp.stkdistributions AS x
JOIN h_target_permno AS p USING (permno)
WHERE x.disexdt >= DATE '2003-01-01' AND x.disexdt < DATE '2024-01-01'
ORDER BY x.permno, x.disexdt, x.disseqnbr;

-- Export 4, delisting evidence. Resolve any halted or terminated position offline.
SELECT e.*
FROM crsp.stkdelists AS e
JOIN h_target_permno AS p USING (permno)
WHERE e.delistingdt >= DATE '2003-01-01' AND e.delistingdt < DATE '2024-01-01'
ORDER BY e.permno, e.delistingdt;
