use std::{error::Error, fs, time::Instant};
use survey_core::GroupedMean;

fn main() -> Result<(), Box<dyn Error>> {
    let input = fs::read_to_string("input.csv")?;
    let (mut h, mut ids, mut w, mut y) = (vec![], vec![], vec![], vec![]);
    for line in input.lines().skip(1) {
        let mut row = line.split(',');
        h.push(row.next().ok_or("missing stratum")?.parse()?);
        ids.push(row.next().ok_or("missing PSU")?.parse()?);
        w.push(row.next().ok_or("missing weight")?.parse()?);
        y.push(row.next().ok_or("missing y")?.parse()?);
    }
    let mut plan = GroupedMean::new(&h, &ids, &w)?;
    let start = Instant::now();
    let (mean, se) = plan.estimate(&y)?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    println!("{ms} {mean} {se}");
    Ok(())
}
