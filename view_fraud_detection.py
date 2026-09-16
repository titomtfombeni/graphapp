class View:
    
    def showrunmsg(self, msg, msgtype=0):
        
        if msgtype == 0:
            outmsg = '| ' + msg + ' |'
            msgline = '\n' + '| ' + '=====' * 10 + ' |' + '\n' + outmsg

        if msgtype == 1:
            outmsg = '| ' + msg + ' |'
            msgline = '\n' + '| ' + '- . -' * 10 + ' |' + '\n' + outmsg
            
        if msgtype == 2:
            msgline = '  ... ' + msg
            
        if msgtype == 3:
            msgline = '  ... ... ' + msg
            
        if msgtype == 4:
            msgline = '  ... ...  ... ' + msg
            
        if msgtype == 5:
            outmsg = '\n' + '| ' + msg + ' |'
            msgline = outmsg + '\n' + '| ' + '=====' * 10 + ' |'
            
        if msgtype == 9:
            msgline = msg
            
        if msgtype == 10:
            msgline = '\n'
        
        print(msgline)
        
    def showresult(self, output):
        print('\n' + '| ' + '=====' * 10 + ' |')
        print(output)
