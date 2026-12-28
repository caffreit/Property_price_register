"""Arrival times of one train on every weekday between two dates, from Irish Rail's public feed.
python -m viz.rail_fetch E109 2026-09-01 2026-11-30"""
import csv, datetime as D, re, sys, time, urllib.parse, urllib.request

URL = "http://api.irishrail.ie/realtime/realtime.asmx/getTrainMovementsXML?"


def stops(code, day):
    x = urllib.request.urlopen(URL + urllib.parse.urlencode(dict(TrainId=code, TrainDate=day.strftime("%d %b %Y"))), timeout=30).read().decode()
    return [{k: v.strip() for k, v in re.findall(r"<(\w+)>([^<]*)</\1>", b)} for b in re.findall(r"<objTrainMovements>(.*?)</objTrainMovements>", x, re.S)]


if __name__ == "__main__":
    code, a, b = sys.argv[1], *map(D.date.fromisoformat, sys.argv[2:4]); w = csv.writer(open(f"assets/data/rail_{code}.csv", "w")); w.writerow(["date", "origin", "code", "stop", "order", "type", "scheduled", "actual"])
    while a <= b:
        if a.weekday() < 5:
            for s in stops(code, a): w.writerow([a, s.get("TrainOrigin"), s.get("LocationCode"), s.get("LocationFullName"), s.get("LocationOrder"), s.get("LocationType"), s.get("ScheduledArrival"), s.get("Arrival")])
            time.sleep(.3)
        a += D.timedelta(1)
