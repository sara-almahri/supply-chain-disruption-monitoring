# Supply network

`supply_network.csv` is the supply network on which disruptions are traced in Chapters 4 and 5 (Section 4.4.1). It was
compiled from commercial and publicly available sources and gives partial coverage of electric vehicle manufacturing and
its critical mineral suppliers. It is separate from the graphs extracted in Chapter 3.

Each row is one supply link from a supplier to a customer, with the industry and country of both companies. The network
has 6,222 companies in 96 countries and 24 industries, and 16,640 supply links. Each company has one country and one
industry.

`cleaning/` holds the rules by which the source file was cleaned: variant company names were merged, each company was
given one country and one industry, and duplicate links were removed. The source file itself is not distributed.

| File | Contents |
|---|---|
| `cleaning/company_merges.csv` | Variant names, the name each is merged into, and the reason |
| `cleaning/company_attributes.csv` | Reviewed countries of companies whose recorded values disagree |
| `cleaning/cleaning_report.json` | Every merged name, assigned country or industry, and the number of links removed |
| `../scripts/clean_network.py` | The rules as code |

`python scripts/load_network.py` loads the network into Neo4j.
