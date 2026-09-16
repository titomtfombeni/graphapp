import os
import pandas as pd
import numpy as np
import sqlite3 as sql
import networkx as nx
import matplotlib.pyplot as plt

from typing import List
from dataclasses import dataclass, field
from datetime import datetime, timedelta


class Model:
    def __init__(self):
        self.settings = Settings()
        self.data = Data()
        self.utils = Utilities()
        self.syntheticdata = GenerateAMLData()
        

class Graph:

    def create_nx_graph(self, args):
        
        source, target, nodedata, edgedata, nodefield, nodetype = args
        
        edgepairs = list(zip(edgedata[source], edgedata[target]))
        
        edgeattr = edgedata.set_index([source, target]).T.to_dict()
        
        G = nx.Graph()
        
        nodes = [(nodeattr[nodefield], nodeattr) for nodeattr in nodedata.to_dict(orient="records")]
        G.add_nodes_from(nodes, nodeattr=True, type=nodetype)
        
        G.add_edges_from(edgepairs)
        
        nx.set_edge_attributes(G, edgeattr)
        
        return G

    def centrality_table(self, g: nx.Graph, normalised=False):
        # 
        degreedict = dict(g.degree)
        degreekeys = list(degreedict.keys())
        degreevals = list(degreedict.values())
        # 
        if ~normalised:
            centralitydf = pd.DataFrame({
                'NodeNames': degreekeys,
                'Degree_Centrality_Nbrs': degreevals,
            })
        else:
            centralitydf = pd.DataFrame({
                'NodeNames': degreekeys,
                'Degree_Centrality_Nbrs': degreevals,
                'Degree_Centrality': list(nx.degree_centrality(g).values()),
                'Betweenness_Centrality': list(nx.betweenness_centrality(g, normalized=True, endpoints=True).values()),
                'Closeness_Centrality': list(nx.closeness_centrality(g).values()),
                'Load_Centrality': list(nx.load_centrality(g).values()),
                'PageRank': list(nx.pagerank(g).values()),
            })
        return centralitydf

    def get_edge_colours(graphobj: nx.Graph, defaultcolour='#4D4D4D'):
        return [defaultcolour] * len(graphobj.edges)

    def get_edge_weights(self, graphobj: nx.Graph, defaultweight=0.5):
        return [defaultweight] * len(graphobj.edges)
    
    def get_graph_layout(self, graphobj: nx.Graph, graphtype='spring', rndseed=10374196):
        if graphtype == 'spring':
            return nx.spring_layout(graphobj, seed=rndseed)
        elif graphtype == 'kamada':
            return nx.kamada_kawai_layout(graphobj)
        elif graphtype == 'random':
            return nx.random_layout(graphobj, seed=rndseed)
        elif graphtype == 'spectral':
            return nx.spectral_layout(graphobj)
        else:
            return nx.random_layout(graphobj, seed=rndseed)

    def colormap_dict(self):
        return {
            'tab20b': plt.cm.tab20b,
            'viridis': plt.cm.viridis,
            'YlGn': plt.cm.YlGn,
            'summer': plt.cm.summer,
            'Greens': plt.cm.Greens_r,
            'tab20': plt.cm.tab20,
            'set1': plt.cm.Set1,
            'dark': plt.cm.Dark2,
            'accent': plt.cm.Accent,
            'brg': plt.cm.brg
            }

    def get_cmap_colours(self, colourtype='tab20b'):
        return self.colormap_dict().get(colourtype, plt.cm.tab20b)

    def get_node_size_nbrs(self, graphobj: nx.Graph):
        degrees = dict(graphobj.degree())
        node_degree_df = pd.DataFrame(degrees.items(), columns=['nodes', 'degrees'])
        return node_degree_df

    def flag_graph_by_node_degree(self, graphobj: nx.Graph, degree_thresh=1, applyfilter=False, colourtype=None):
        
        COLOR_CODE_01 = '#5D69B1'
        COLOR_CODE_02 = '#DE425B'
        
        node_degree_df = self.get_node_size_nbrs(graphobj)
        node_sizes = node_degree_df['degrees'] ** 0.5

        if colourtype is not None:
            color_code_high = COLOR_CODE_01
            color_code_low = COLOR_CODE_02
            color_map = self.get_cmap_colours(colourtype)
        else:
            color_code_high = COLOR_CODE_02
            color_code_low = COLOR_CODE_01
            color_map = None

        positionflags = [degree >= degree_thresh for degree in node_degree_df['degrees']]
        node_colours = [color_code_high if flag else color_code_low for flag in positionflags]

        nodeflagdf = pd.DataFrame({
            'nodes': node_degree_df['nodes'],
            'degrees': node_degree_df['degrees'],
            'nodesizes': node_sizes,
            'nodecolours': node_colours,
            'positionflags': positionflags,
        })

        if applyfilter:
            nodeflagdf = nodeflagdf[nodeflagdf['positionflags']]
            G = graphobj.subgraph(nodeflagdf['nodes'])
        else:
            G = graphobj

        return G, color_map, nodeflagdf



class Data:
    
    # read data from sqlite database
    def read_db_table(self, table_name, dbasepath, maxrowcnt=1e16, tonumpy=False):
        try:
            with sql.connect(dbasepath, timeout=42) as conn:
                sqlite_select_query = f'SELECT * from {table_name} limit {int(maxrowcnt)}'
                df = pd.read_sql_query(sqlite_select_query, conn)
            if tonumpy:
                return df.to_numpy(), df.columns
            else:
                return df
                
        except sql.Error as error:
            print(f'Failed to read data from {table_name}: {error}')

    def create_sqlite_table(self, dbasepath, table_name):
        # Connect to the SQLite database
        with sql.connect(dbasepath, timeout=42) as conn:
            # Define the SQL query to create the table if it doesn't exist
            sql_query = f'''
                CREATE TABLE IF NOT EXISTS {table_name} (
                    ID INTEGER,
                    payer_name_norm TEXT,
                    beneficiary_name_norm TEXT,
                    amount_usd TEXT,
                    count INTEGER,
                    sum REAL,
                    mean REAL,
                    median REAL,
                    max REAL,
                    std REAL,
                    cov REAL,
                    amtbins TEXT,	
                    cntbins TEXT
                )
            '''
            
            # Create a cursor object
            cur = conn.cursor()
            
            # Execute the SQL query to create the table
            cur.execute(sql_query)
            
            # Commit the changes to the database
            conn.commit()
    
    def write_to_sqlite_table(self, datadf: pd.DataFrame, table_name, dbasepath):
        with sql.connect(dbasepath, timeout=42) as conn:
            datadf.to_sql(table_name, conn, if_exists='replace', index = False)
    
    def get_edge_pivot(self, datadf, source, target, calcfield, agglist=['count']):
        
        # Combine unique values from source and target columns
        nodevec = np.unique(np.concatenate([datadf[source], datadf[target]]))
        
        # Group by source and target columns, calculate the aggregated values for calcfield
        pivotdf = datadf.groupby([source, target])[calcfield].agg(agglist).reset_index().fillna(0)
        
        return pivotdf
    
    def fill_digit(self, num, digits):
        return str(num).zfill(digits)

    def get_pctle_bins(self, datavec, pctlvec, binprefix='databin'):
        # Calculate percentiles using NumPy
        binvec = np.percentile(datavec, pctlvec)
        
        mn, mx, shift = min(datavec), max(datavec), 0.1
        mnfact = 1 - shift if mn > 0 else 1 + shift
        mxfact = 1 + shift if mx > 0 else 1 - shift
        
        # 
        lowerend = list(binvec)
        upperend = [lowerend[1]]
        for i in range(len(lowerend) - 2):
            upperend.append(lowerend[i+2])
        upperend.append(mxfact*mx)
        lowerend[0] = mnfact * mn #lowerend[0]
        # 
        binstr = [binprefix + f"{i+1:02}" for i in range(len(lowerend))]
        
        # Create a DataFrame directly from NumPy arrays
        bin_ranges = {
            'lower': lowerend,
            'upper': upperend,
            binprefix: binstr,
        }
        return pd.DataFrame(bin_ranges)

    def find_data_bins(self, datavec, pctlvec, binprefix='databin'):
        
        databins = self.get_pctle_bins(datavec, pctlvec, binprefix)
        lower_bounds = databins['lower'].values
        upper_bounds = databins['upper'].values
        bin_labels = databins[binprefix].values

        # Create an index array for mapping values to bins
        indices = np.digitize(datavec, bins=upper_bounds, right=False)

        # Ensure indices are within valid bounds
        indices[indices < 0] = 0
        indices[indices >= len(bin_labels)] = len(bin_labels) - 1

        # Map indices to bin labels
        binsvec = bin_labels[indices]

        return pd.DataFrame(binsvec, columns=[binprefix])
    
    def insert_data_df_col(self, datadf, insertdf):
        cols = insertdf.columns
        for col in cols:
            datadf[col] = insertdf[col]
        return datadf
    
    def get_data_count(self, X: np.array):        
        return len(X)
    
    def get_data_sum(self, X: np.array):        
        return sum(X)
    
    def get_data_ave(self, X: np.array):        
        return sum(X) / len(X) if len(X) > 0 else 0
            
    def get_data_median(self, X: np.array):        
        return np.median(X)
    
    def get_data_max(self, X: np.array):        
        return np.max(X)
    
    def get_data_std(self, X: np.array):
        avg = sum(X) / len(X) if len(X) > 0 else 0
        return (sum((X - avg) ** 2) / len(X)) ** 0.5 if len(X) > 0 else 0

    def get_data_cov(self, X: np.array):
        avg = self.get_data_ave(X); std = self.get_data_std(X)
        return 100 * std / avg if avg != 0 else 0
    
    def get_data_stats(self, X: np.ndarray) -> dict:
        
        if len(X) == 0:
            return {
                "count": 0,
                "sum": 0,
                "average": 0,
                "median": 0,
                "max": 0,
                "std": 0,
                "cov": 0,
            }
        
        count = len(X)
        data_sum = np.sum(X)
        average = data_sum / count
        median = np.median(X)
        max_value = np.max(X)
        std_deviation = np.std(X)
        
        if average == 0:
            coeff_variation = 0
        else:
            coeff_variation = 100 * std_deviation / average
        
        return {
            "count": count,
            "sum": data_sum,
            "average": average,
            "median": median,
            "max": max_value,
            "std": std_deviation,
            "cov": coeff_variation,
        }
    
    def filldigits(self, num, digits):
        return str(num).zfill(digits)
    
    def extract_calcfield_to_df(self, datadf: pd.DataFrame, calcfield):
        
        # Extract the calcfield as a DataFrame - convert low level losses into a dataframe
        calcvec = datadf[calcfield]
        calcfielddf = pd.DataFrame([list(row) for row in calcvec.values]).fillna(0)
        
        # Rename the columns
        calcfielddf.columns = [f"{calcfield}_{str(i).zfill(4)}" for i in calcfielddf.columns]
        
        # Concatenate the new DataFrame with the original DataFrame
        datadf = pd.concat([datadf, calcfielddf], axis=1)
        
        # remove column with the BLOBS
        datadf = datadf.drop(calcfield, axis=1)
        
        return datadf
    
    def get_grouped(self, datatbl: pd.DataFrame, calcfield, grpbylist):
        return datatbl.groupby(grpbylist)[calcfield].apply(np.array).reset_index()
        
    def get_grouped_stats(self, grouped: pd.DataFrame, calcfield):
        # Calculate the count, sum, mean, median, max, std, and cov of calcfield values
        grouped['count'] = grouped[calcfield].apply(self.get_data_count)
        grouped['sum'] = grouped[calcfield].apply(self.get_data_sum)
        grouped['mean'] = grouped[calcfield].apply(self.get_data_ave)
        grouped['median'] = grouped[calcfield].apply(self.get_data_median)
        grouped['max'] = grouped[calcfield].apply(self.get_data_max)
        grouped['std'] = grouped[calcfield].apply(self.get_data_std)
        grouped['cov'] = grouped[calcfield].apply(self.get_data_cov)
        return grouped
        
    def build_edge_data(self, datatbl: pd.DataFrame, args):
        
        source, target, calcfield, sortby, pctles = args
        # 
        grpbylist = [source, target]
        edgegrouped = self.get_grouped(datatbl, calcfield, grpbylist)
        
        # calculate edge pair statistics
        edgegrouped =  self.get_grouped_stats(edgegrouped, calcfield)
        
        # Calculate two sets on bins for further analysis
        amtbinvec = self.find_data_bins(edgegrouped['sum'],   pctles[0], binprefix='amtbins')
        cntbinvec = self.find_data_bins(edgegrouped['count'], pctles[1], binprefix='cntbins')
        
        # Insert bins to main dataframe
        edgegrouped = self.insert_data_df_col(edgegrouped, amtbinvec)
        edgegrouped = self.insert_data_df_col(edgegrouped, cntbinvec)
        
        # Sort the dataframe in descending order
        edgegrouped = edgegrouped.sort_values(by=[sortby], ascending=False).reset_index(drop=True)
        
        # move calcfield to the end
        amtsvec = edgegrouped[calcfield]
        edgegrouped = edgegrouped.drop(calcfield, axis=1)
        edgegrouped[calcfield] = amtsvec

        return edgegrouped
    
    def filter_edge_data(self, datadf: pd.DataFrame, args):
        # 
        srcvalue, sourcefield, tgtvalue, targetfield, calcfield = args
        # 
        edgeinfo = datadf[(datadf[sourcefield]==srcvalue) & (datadf[targetfield]==tgtvalue)]
        
        statdf = edgeinfo.loc[:, ~edgeinfo.columns.str.startswith(calcfield)]
        stats = statdf.to_dict('records')[0]
        # 
        return stats #| amtdict
        # 
    
    def add_string_to_list_items(self, oldlist, addstr):
        if not oldlist: return []
        return [f"{item}_{addstr}" for item in oldlist if isinstance(item, str)]    
    
    def build_node_data(self, datatbl: pd.DataFrame, args):
        source, target, calcfield, sortby, pctles, nodescol = args

        column_mapping  = {
            'count': self.get_data_count,
            'sum': self.get_data_sum,
            'mean': self.get_data_ave,
            'median': self.get_data_median,
            'max': self.get_data_max,
            'std': self.get_data_std,
            'cov': self.get_data_cov
        }        

        stats_functions = list(column_mapping.values())
        column_names = [nodescol] + list(column_mapping.keys())
        
        srcgrouped = datatbl.groupby(source)[calcfield].agg(stats_functions).reset_index()
        tgtgrouped = datatbl.groupby(target)[calcfield].agg(stats_functions).reset_index()
        
        # Rename columns for source and target
        srcgrouped.columns = [f'{col}_src' if col != source else nodescol for col in column_names]
        tgtgrouped.columns = [f'{col}_tgt' if col != target else nodescol for col in column_names]

        srcgrouped.rename(columns = {nodescol + '_src': nodescol}, inplace = True)
        tgtgrouped.rename(columns = {nodescol + '_tgt': nodescol}, inplace = True)
        
        # Merge the source and target DataFrames on nodescol
        nodegrouped = pd.merge(srcgrouped, tgtgrouped, on=nodescol, how='outer').fillna(0)
        
        nodegrouped['count'] = nodegrouped['count_src'] + nodegrouped['count_tgt']
        nodegrouped['sum'] = nodegrouped['sum_src'] + nodegrouped['sum_tgt']
        nodegrouped['ave'] = nodegrouped['sum'] / nodegrouped['count']
        
        # Sort the dataframe in descending order
        nodegrouped = nodegrouped.sort_values(by=[sortby], ascending=False).reset_index(drop=True)

        return nodegrouped
    
    def get_topn_table(self, datadf, datafield, datavalue, topnfield, topn=5):
        # tmpdata = datadf[(datadf[datafield]==datavalue)].nlargest(topn, topnfield)
        return datadf[(datadf[datafield]==datavalue)].nlargest(topn, topnfield)
    
    def build_top_table_for_field(self, datadf: pd.DataFrame, args, topn=5, topm=5):
        # 
        cols = datadf.columns
        sourcefield, sourcevalue, topnfield, targetfield = args
        topntbl = self.get_topn_table(datadf, sourcefield, sourcevalue, topnfield, topn)
        # 
        subdatavec = topntbl[targetfield].values
        # 
        toptbl = pd.DataFrame()
        for item in subdatavec:
            topmtbl = self.get_topn_table(datadf, targetfield, item, topnfield, topm)
            toptbl = pd.concat([toptbl, topmtbl], axis=0)
        # 
        return toptbl
    
    
    
    
    
    
    
    
    # Simulate banking transactions data
    def simulate_transactions(self, num_transactions=1000):
        
        start_date = datetime(2022, 1, 1)
        
        # Generate random days, accounts, and amounts
        days = np.random.randint(1, 31, num_transactions)
        accounts = np.random.randint(1000, 10000, num_transactions)
        amounts = np.round(np.random.uniform(100, 10000, num_transactions), 2)
        
        # Calculate transaction dates
        dates = np.array([start_date + timedelta(days=int(day)) for day in days], dtype='datetime64[D]')
        
        # Create a DataFrame to store transactions
        transactions = pd.DataFrame({'Date': dates, 'Account': accounts, 'Amount': amounts})
        
        return transactions        
        
class Utilities:
    

    @staticmethod
    def fill_digit(num, digits):
        return str(num).zfill(digits)
    
    @staticmethod
    def separate1000s(nbr_value: float, separator: str = ',', nbr_decimals: int = 0):
        thousep = []
        if isinstance(nbr_value, float) or isinstance(nbr_value, int):
            return f'{np.round(nbr_value, nbr_decimals):,}'\
                .replace(',', separator)

        elif isinstance(nbr_value, list):  # will work only for 1-dimensional lists
            return [f'{np.round(sep1000, nbr_decimals):,}'
                    .replace(',', separator) for sep1000 in nbr_value]

        elif isinstance(nbr_value, np.ndarray):  # will work only for numpy arrays
            mat = np.round(nbr_value, nbr_decimals).tolist()
            for row in mat:
                thousep.append([f'{np.round(sep1000, nbr_decimals):,}'
                                .replace(',', separator) for sep1000 in row])
            return np.array(thousep)

    @staticmethod
    def get_elapsed_time(start_time, end_time, num_decimals=4):

        time_gap = end_time - start_time

        time_units = [(60, 'sec(s)'),
                      (60 * 60, 'min(s)'),
                      (60 * 60 * 60, 'hr(s)'),
                      (60 * 60 * 60 * 24, 'day(s)')]

        for time_unit, time_fact in time_units:
            if time_gap < time_unit:
                runtime = round(
                    time_gap / max(time_unit / 60, 1), num_decimals)
                return f"Est. run time {runtime} {time_fact}"

    @staticmethod
    def create_date_time_str():
        dt = datetime.now()
        yr = str(dt.year)
        mm = f'{dt.month:02}'
        dd = f'{dt.day:02}'
        hh = f'{dt.hour:02}'
        mn = f'{dt.minute:02}'
        sc = f'{dt.second:02}'
        return f'_{yr}{mm}{dd}_{hh}h{mn}m{sc}s'    

    @staticmethod
    def str2float(float_string: str) -> float:
        try:
            if isinstance(float_string, np.ndarray):  # will work only for numpy arrays
                return np.char.replace(np.char.replace(float_string, ',', ''), ' ', '').astype(float)

            elif isinstance(float_string, list):  # will work only for 1-dimensional lists
                return [float(str2f.replace(',', '').replace(' ', '')) for str2f in float_string]

            elif isinstance(float_string, str):
                return float(float_string.replace(',', '').replace(' ', ''))

        except ValueError:
            raise Exception('Input "{}" must contain numbers only'.format(
                float_string)) from None


class Settings:
     def __init__(self):
         self.dbpaths = ModelDBPaths()
         self.modelsettings = ModelSettings()


@dataclass
class ModelDBPaths:
    
    def get_basepath():
        return os.getcwd()
    
    def get_datapath(datafolder):
        return os.path.join(os.path.dirname(__file__), datafolder)
    
    def get_dburl(datapath, dbasename):
        return os.path.join(datapath, dbasename)

    def get_results_path(datapath, resultfolder):
        return os.path.join(datapath, resultfolder)
    # 
    dbasename: str   = ''
    rawdatatblname: str = ''
    edgedatatblname: str = ''
    nodedatatblname: str =''
    maxdbrows: int   = 1e16
    # 
    basepath: str    = get_basepath()
    datapath: str    = get_datapath('data')
    dburl: str       = get_dburl(datapath, dbasename)
    resultspath: str = get_results_path(datapath, 'results')
    
@dataclass
class ModelSettings:
    # 
    source:    str = ''
    target:    str = ''
    calcfield: str = ''
    sortby:    str = ''
    # 
    agglist:   List[str] =  field(default_factory = lambda: [])
    sumpctles: List[float] =  field(default_factory = lambda: [])
    cntpctles: List[float] =  field(default_factory = lambda: [])

    # source:    str = 'payer_name_norm'
    # target:    str = 'beneficiary_name_norm'
    # calcfield: str = 'amount_usd'
    # sortby:    str = 'count'
    # # 
    # agglist:   List[str] =  field(default_factory = lambda: ['count', 'sum', 'mean', 'median', 'max', 'std'])
    # sumpctles: List[float] =  field(default_factory = lambda: [10, 25, 50, 75, 90, 95, 98, 99])
    # cntpctles: List[float] =  field(default_factory = lambda: [50, 75, 95, 98, 99.5])







class GenerateAMLData:
    # # Define parameters
    # start_date = datetime(2023, 1, 1)
    # end_date = datetime(2023, 12, 31)
    # num_transactions = 1000

    # Generate synthetic data for transactions
    def generate_synthetic_data(self, start_date, end_date, num_transactions):
        
        transaction_dates = np.random.choice(pd.date_range(start_date, end_date), num_transactions)
        sender_accounts = np.random.randint(1000, 9999, num_transactions)
        receiver_accounts = np.random.randint(1000, 9999, num_transactions)
        transaction_amounts = np.round(np.random.uniform(100, 100000, num_transactions), 2)
        
        data = pd.DataFrame({
            'TransactionDate': transaction_dates,
            'SenderAccount': sender_accounts,
            'ReceiverAccount': receiver_accounts,
            'TransactionAmount': transaction_amounts
        })
        
        return data

    # Simulate structuring typology (multiple small transactions)
    def simulate_structuring(self, data, fraction=0.1, max_transactions=10):
        #
        structuring_data = data.sample(frac=fraction)
        num_rows = len(structuring_data)
        num_small_transactions = np.random.randint(2, max_transactions, num_rows)
        small_transaction_amounts = structuring_data['TransactionAmount'] / num_small_transactions

        # Create arrays for each column in the small transactions
        trans_date = np.repeat(structuring_data['TransactionDate'], num_small_transactions)
        sourceacct = np.repeat(structuring_data['SenderAccount'], num_small_transactions)
        targetacct = np.repeat(structuring_data['ReceiverAccount'], num_small_transactions)
        txnamount = small_transaction_amounts.repeat(num_small_transactions)

        # Create a DataFrame for small transactions
        small_transactions = pd.DataFrame({
            'TransactionDate': trans_date,
            'SenderAccount': sourceacct,
            'ReceiverAccount': targetacct,
            'TransactionAmount': txnamount
        })

        # Concatenate the original data with the small transactions
        new_data = pd.concat([data, small_transactions], ignore_index=True)
        
        return new_data
        
    # Simulate layering typology (complex transactions)
    def simulate_layering(self, data, fraction=0.1):
        
        # Sample a fraction of data
        layering_data = data.sample(frac=fraction)

        # Calculate the number of complex transactions for each row
        num_complex_transactions = np.random.randint(2, 5, len(layering_data))
        
        # Create arrays for each column of complex transactions
        trans_date = np.repeat(layering_data['TransactionDate'], num_complex_transactions)
        sourceacct = np.repeat(layering_data['SenderAccount'], num_complex_transactions)
        
        # Generate random receiver account numbers
        num_total_complex_transactions = np.sum(num_complex_transactions)
        receiveracct = np.random.randint(1000, 9999, num_total_complex_transactions)
        
        # Generate random transaction amounts
        txnamount = np.round(np.random.uniform(100, 10000, num_total_complex_transactions), 2)

        # Create a DataFrame for complex transactions
        complex_transactions = pd.DataFrame({
            'TransactionDate': trans_date,
            'SenderAccount': sourceacct,
            'ReceiverAccount': receiveracct,
            'TransactionAmount': txnamount
        })

        # Concatenate the original data with the complex transactions
        new_data = pd.concat([data, complex_transactions], ignore_index=True)

        return new_data       

    # Simulate suspicious transactions (abnormal amounts)
    def simulate_suspicious_transactions(self, data, fraction=0.1):
        suspicious_data = data.sample(frac=fraction)
        
        new_rows = []
        for idx, row in suspicious_data.iterrows():
            suspicious_transaction = {
                'TransactionDate': row['TransactionDate'],
                'SenderAccount': row['SenderAccount'],
                'ReceiverAccount': row['ReceiverAccount'],
                'TransactionAmount': row['TransactionAmount'] * 1.5
            }
            new_rows.append(suspicious_transaction)
        
        return pd.concat([data, pd.DataFrame(new_rows, columns=data.columns)], ignore_index=True)

    def generate_aml_typologies(self, start_date, end_date, num_transactions):
        # Generate synthetic transaction data
        transaction_data = self.generate_synthetic_data(start_date, end_date, num_transactions)

        # Simulate typologies
        transaction_data = self.simulate_structuring(transaction_data)
        transaction_data = self.simulate_layering(transaction_data)

        # Save the synthetic data to a CSV file
        transaction_data.to_csv('synthetic_transaction_data.csv', index=False)

        return transaction_data
