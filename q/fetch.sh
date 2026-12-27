set -eu
curl -fsSL --retry 3 https://raw.githubusercontent.com/rsm-kvootla/ABTest-DonationStrategy-KarlanList/main/karlan_list_2007.dta -o q/karlan_list_2007.dta
echo '7d13b9c4394c567a663c9eed27e1212204b65fe284f64edc772d7f61bdb330b5  q/karlan_list_2007.dta' | sha256sum -c -
