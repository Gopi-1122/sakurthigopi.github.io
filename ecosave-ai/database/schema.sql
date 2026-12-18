-- EcoSave AI — PostgreSQL schema (demo/MVP design)
-- Multi-organisation, role-based access, donation traceability, audit log.

CREATE TYPE user_role AS ENUM ('retail_manager', 'restaurant', 'charity', 'admin');
CREATE TYPE org_type AS ENUM ('supermarket', 'restaurant', 'charity', 'platform');
CREATE TYPE donation_status AS ENUM ('pending_collection', 'collected', 'rejected', 'expired');

CREATE TABLE organisations (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    type org_type NOT NULL,
    postcode TEXT,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    organisation_id INT REFERENCES organisations(id),
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,          -- never store plain passwords
    role user_role NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE products (
    id SERIAL PRIMARY KEY,
    organisation_id INT REFERENCES organisations(id),
    name TEXT NOT NULL,
    category TEXT NOT NULL,               -- bakery, sandwiches, dairy, produce, ready_meals
    unit_price_gbp NUMERIC(8,2),
    shelf_life_days INT,
    allergens TEXT[] DEFAULT '{}'
);

CREATE TABLE inventory (
    id SERIAL PRIMARY KEY,
    product_id INT REFERENCES products(id),
    quantity INT NOT NULL CHECK (quantity >= 0),
    use_by DATE,                          -- safety date
    best_before DATE,                     -- quality date
    storage TEXT CHECK (storage IN ('ambient','chilled','frozen')),
    storage_ok BOOLEAN DEFAULT TRUE,
    recorded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE sales_history (
    id SERIAL PRIMARY KEY,
    product_id INT REFERENCES products(id),
    sale_date DATE NOT NULL,
    demand_qty INT NOT NULL,
    waste_qty INT DEFAULT 0,
    promotion BOOLEAN DEFAULT FALSE,
    temperature_c REAL,
    rain_mm REAL,
    UNIQUE (product_id, sale_date)
);

CREATE TABLE predictions (
    id SERIAL PRIMARY KEY,
    product_id INT REFERENCES products(id),
    prediction_date DATE NOT NULL,
    predicted_demand REAL NOT NULL,
    model_version TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE charities (
    id SERIAL PRIMARY KEY,
    organisation_id INT REFERENCES organisations(id),
    categories_needed TEXT[] DEFAULT '{}',
    capacity_units INT,
    storage_capabilities TEXT[] DEFAULT '{ambient,chilled}',
    allergen_restrictions TEXT[] DEFAULT '{}'
);

CREATE TABLE donations (
    id SERIAL PRIMARY KEY,
    inventory_id INT REFERENCES inventory(id),
    charity_id INT REFERENCES charities(id),
    quantity INT NOT NULL,
    match_score INT,
    match_explanation TEXT,
    status donation_status DEFAULT 'pending_collection',
    created_at TIMESTAMPTZ DEFAULT now(),
    collected_at TIMESTAMPTZ
);

CREATE TABLE audit_log (
    id SERIAL PRIMARY KEY,
    user_id INT REFERENCES users(id),
    action TEXT NOT NULL,
    entity TEXT,
    entity_id INT,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_sales_product_date ON sales_history(product_id, sale_date);
CREATE INDEX idx_inventory_product ON inventory(product_id);
CREATE INDEX idx_donations_status ON donations(status);
