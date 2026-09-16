import src.model_fraud_detection as model
import view_fraud_detection as view
from dataclasses import dataclass

class Session:
    def __init__(self):
        # 
        self.model = model.Model()
        self.view = view.View()
        self.graph = model.Graph()
        # 
        self.stages = Stages()
        # 
        self.settings = self.model.settings
        self.data = self.model.data
        self.utils = self.model.utils
        self.synth = self.model.syntheticdata 
        # 
        self.tbls = {
                     'rawdata': [],
                     'edgedata': [],
                     'nodedata': [],
                     'tbl4one': [],
                     }
        self.objs = {
                     'G': [],
        }
        # 
        self.runinputs = None
        # 
        
        
    # =================== METHODS RUN CALCS & SHOW SOME RESULT ===================
    
    def build_edge_and_node_tables(self):#, args):
        if not self.stages.totaltablebuild:
            
            # ==================================================
            # importthe raw data
            self.run_read_db_table()
                
            # ==================================================
            # create edge table
            self.run_build_edge_data()
            
            # ==================================================
            # create node table
            self.run_build_node_data()
            
            # # ==================================================
            # # create a sub table based on selected source value
            # self.run_build_top_table_for_field(args)
            
            # ==================================================
            # write tables to sqlite data using pandas
            self.run_write_to_sqlite_table()
        
            if self.stages.importrawdata & \
               self.stages.buildedgetbl & \
               self.stages.buildnodetbl & \
               self.stages.edgetblhasdata & \
               self.stages.nodetblhasdata:
                
                self.stages.totaltablebuild = True
    
    def get_model_inputs(self):
        # ==================================================
        source = self.settings.modelsettings.source
        target = self.settings.modelsettings.target
        calcfield = self.settings.modelsettings.calcfield
        sortby =  self.settings.modelsettings.sortby
        # 
        nodescol = self.settings.modelsettings.nodescol
        agglist = self.settings.modelsettings.agglist
        sumpctles = self.settings.modelsettings.sumpctles
        cntpctles = self.settings.modelsettings.cntpctles
        # 
        rawdatatblname = self.settings.dbpaths.rawdatatblname
        datapath = self.settings.dbpaths.datapath
        dbasename = self.settings.dbpaths.dbasename
        dburl = self.settings.dbpaths.dburl + dbasename
        self.settings.dbpaths.dburl = dburl
        resultspath = self.settings.dbpaths.resultspath
        # 
        self.runinputs = {'source': source,
                          'target': target,
                          'calcfield': calcfield,
                          'sortby': sortby,
                          'nodescol': nodescol,
                          'agglist': agglist,
                          'sumpctles': sumpctles,
                          'cntpctles': cntpctles,
                          'rawdatatblname': rawdatatblname,
                          'datapath': datapath,
                          'dbasename': dbasename,
                          'dburl': dburl,
                          'resultspath': resultspath}
        
        return self.runinputs
        return 
    
    def run_read_db_table(self):
        # self.stages.importrawdata = True
        if not self.stages.importrawdata:
            # 
            msg = 'Reading in the modelling data'
            self.show_calc_msg(msg, 0)
            # 
            self.tbls['rawdata'] = self.read_db_table(self.runinputs['rawdatatblname'], self.runinputs['dburl'])
            self.stages.importrawdata = True
            # 
            self.show_calc_msg('DONE: ' + msg, 5)
            
    def run_build_edge_data(self):
        # self.stages.buildedgetbl = True
        if not self.stages.buildedgetbl and self.stages.importrawdata:
            # 
            msg = 'Building up edge table'
            self.show_calc_msg(msg, 0)
            # 
            rawdf = self.tbls['rawdata']
            runargs = self.runinputs['source'], self.runinputs['target'], self.runinputs['calcfield'], \
                   self.runinputs['sortby'],  (self.runinputs['sumpctles'],  self.runinputs['cntpctles']) 
            self.tbls['edgedata'] = self.build_edge_data(rawdf, runargs)
            self.stages.buildedgetbl = True
            # 
            self.show_calc_msg('DONE: ' + msg, 5)        
    
    def run_build_node_data(self):
        # self.stages.buildnodetbl = True
        if not self.stages.buildnodetbl and self.stages.importrawdata:
            # 
            msg = 'Building up node table'
            self.show_calc_msg(msg, 0)
            # 
            rawdf = self.tbls['rawdata']
            
            runargs = self.runinputs['source'], self.runinputs['target'], self.runinputs['calcfield'], \
                   self.runinputs['sortby'],  (self.runinputs['sumpctles'],  self.runinputs['cntpctles']), \
                   self.runinputs['nodescol']
            self.tbls['nodedata'] = self.build_node_data(rawdf, runargs)
            self.stages.buildnodetbl = True
            # 
            self.show_calc_msg('DONE: ' + msg, 5)
            #     
    
    def run_build_top_table_for_field(self, args):
        # self.stages.buildedgetbl = True
        if self.stages.buildedgetbl:
            # 
            msg = 'Building table for single node from edge data'
            self.show_calc_msg(msg, 0)
            # 
            edgedata = self.tbls['edgedata']
            # 
            topn, topm = args['topn'], args['topm']
            runargs = args['sourcefield'], args['sourcevalue'], args['topnfield'], args['targetfield']
            self.tbls['tbl4one'] = self.build_top_table_for_field(edgedata, runargs, topn, topm)
            # 
            self.show_calc_msg('DONE: ' + msg, 5)    
    
    def run_write_to_sqlite_table(self):
        # self.stages.edgetblhasdata = True
        if not self.stages.edgetblhasdata and \
            self.stages.buildedgetbl:
            # 
            msg = 'Writing Graph Data to database'
            self.show_calc_msg(msg, 0)
            # 
            dburl = self.settings.dbpaths.dburl
            edgetblname = self.settings.dbpaths.edgedatatblname
            nodetblname = self.settings.dbpaths.nodedatatblname
            # 
            edgedf = self.tbls['edgedata']
            self.write_to_sqlite_table(edgedf, edgetblname, dburl)
            self.stages.edgetblhasdata = True
            #
            nodedf = self.tbls['nodedata']
            self.write_to_sqlite_table(nodedf, nodetblname, dburl)
            self.stages.nodetblhasdata = True
            # 
            self.show_calc_msg('DONE: ' + msg, 5)    
        
    # =================== GRAPH METHODS ===================
    def create_nx_graph(self, args):
        return self.graph.create_nx_graph(args)
        
    def get_node_size_nbrs(self, graphobj):
        return self.graph.get_node_size_nbrs(graphobj)
    
    def flag_graph_by_node_degree(self, graphobj, degree_thresh=1, applyfilter=False, colourtype=None):
        return self.graph.flag_graph_by_node_degree(graphobj, degree_thresh, applyfilter, colourtype)
        
    # =================== DATA METHODS ===================
    def read_db_table(self, tblname, dburl, maxrowcount=1e12, tonumpy=False):
        return self.data.read_db_table(tblname, dburl, maxrowcount, tonumpy)

    def create_sqlite_table(self, dbasepath, table_name):
        return self.data.create_sqlite_table(dbasepath, table_name)
    
    def write_to_sqlite_table(self, datadf, table_name, dbasepath):
        return self.data.write_to_sqlite_table(datadf, table_name, dbasepath)
    
    def get_edge_pivot(self, datadf, source, target, calcfield, agglist=['count']):
        return self.data.get_edge_pivot(datadf, source, target, calcfield, agglist)
    
    def get_pctle_bins(self, datavec, pctlvec, binprefix='amtbin'):
        return self.data.get_pctle_bins(datavec, pctlvec, binprefix)
    
    def find_data_bins(self, datavec, pctlvec, binprefix='amtbin'):
        return self.data.find_data_bins(datavec, pctlvec, binprefix)
    
    def insert_data_df_col(self, datadf, insertdf):
        return self.data.insert_data_df_col(datadf, insertdf)
    
    def build_edge_data(self, datadf, args):
        return self.data.build_edge_data(datadf, args)
    
    def filter_edge_data(self, datadf, args):
        return self.data.filter_edge_data(datadf, args)
    
    def build_node_data(self, datadf, args):
        return self.data.build_node_data(datadf, args)
    
    def build_top_table_for_field(self, datadf, args, topn=5, topm=5):
        return self.data.build_top_table_for_field(datadf, args, topn, topm)
    
    
    
    
    
    
    # =================== METHODS TO GENERATE SYNTHETIC TYPOLOGIES ===================
    def generate_dummy_data(self, num_transactions=1000):
        return self.data.simulate_transactions(num_transactions)
        
    # =================== UTILITY METHODS ===================
    def calc_elapsed_time(self, start_time, end_time, num_decimals=4):
        return self.utils.get_elapsed_time(start_time, end_time, num_decimals)
        
    
    # =================== VIEW METHODS ===================
    def show_calc_msg(self, msg, msgtype=0):
        self.view.showrunmsg(msg, msgtype)

    def show_calc_result(self, msg):
        self.view.showresult(msg)


@dataclass
class Stages:
    # 
    importrawdata: bool = False
    buildedgetbl: bool = False
    edgetblexists: bool = False
    edgetblhasdata: bool = False
    buildnodetbl: bool = False
    nodetblexists: bool = False
    nodetblhasdata: bool = False
    totaltablebuild: bool = False
