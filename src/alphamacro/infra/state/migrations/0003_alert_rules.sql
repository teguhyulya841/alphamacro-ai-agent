CREATE TABLE IF NOT EXISTS alert_rules (
    owner TEXT NOT NULL DEFAULT 'default',
    rule_id TEXT NOT NULL,
    rule_json TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (owner, rule_id)
);

CREATE INDEX IF NOT EXISTS idx_alert_rules_owner ON alert_rules (owner);