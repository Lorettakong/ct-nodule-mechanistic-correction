from pathlib import Path
from urllib.request import urlretrieve
import duckdb
from idc_index_data._fetch import index_url
root=Path(__file__).resolve().parent
for file,url in [('ct.parquet',index_url('ct_index')),('nlstx_dataset.csv','https://raw.githubusercontent.com/benVZ/NLSTx/main/nlstx_dataset.csv')]:
    if not (root/file).exists():urlretrieve(url,root/file)
duckdb.sql(f"""copy (select x.*, c.PixelSpacing_row_mm as dy,c.PixelSpacing_col_mm as dx from read_csv_auto('{root}/nlstx_dataset.csv') x left join '{root}/ct.parquet' c on x.seriesinstanceuids=c.SeriesInstanceUID) to '{root}/scaled.csv' (header,format csv)""")
