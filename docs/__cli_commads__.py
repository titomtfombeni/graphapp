"""
    # Database & pipeline status
    graphapp status [--json]

    # Run versioned ingestion pipelines
    graphapp pipeline aml
    graphapp pipeline tprm

    # KRI RAG scorecards, snapshots & history
    graphapp kri show --domain all [--category leading|diagnostic] [--json]
    graphapp kri snapshot --domain all
    graphapp kri history --domain tprm --limit 20

    # TPRM & AML triage directly from terminal
    graphapp tprm cascade --top 10
    graphapp tprm risk --top 10
    graphapp tprm duplicates --threshold 85
    graphapp tprm quality

    graphapp aml risk --top 10
    graphapp aml duplicates --threshold 90
    graphapp aml quality

    # Run GNN missing-dependency benchmark
    graphapp gnn experiment [--epochs 120] [--no-graphsage] [--top-k 3]
    
    # Launch web services
    graphapp serve api --reload
    graphapp serve dashboard

"""