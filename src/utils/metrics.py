def summarize(tasks):
    sizes = [len(v) for v in tasks.values()]
    return {
        "num_tasks": len(tasks),
        #"num_tasks": 4,
        "avg_size": sum(sizes)/len(sizes),
        "max_size": max(sizes),
        "min_size": min(sizes)
    }