"""Generate both the primary and the independently registered supplementary report."""
def publish():
    from victims_r4 import campaign
    campaign()
    from narrative_r4 import publish_report
    publish_report()
