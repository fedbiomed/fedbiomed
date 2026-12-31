import React from 'react';
import axios from 'axios';
import SideNav from './SideNav'
import { Navigate, Outlet, useNavigate} from "react-router-dom";
import {autoLogin, decodeToken, getAccessToken, removeToken, setUser} from "../../store/actions/authActions";
import {useDispatch, useSelector, shallowEqual, connect} from "react-redux";
import {EP_CONFIG_NODE_ENVIRON} from "../../constants";
import {
    EuiCollapsibleNav,
    EuiHeaderSectionItemButton,
    EuiAvatar,
    EuiHeader,
    EuiHeaderSectionItem,
    EuiHeaderSection,
    EuiIcon,
      EuiFlexGroup,
      EuiFlexItem,
      EuiLink,
      EuiPopover,
      EuiSpacer,
      EuiText,
      useGeneratedHtmlId,

} from '@elastic/eui'
import logo from "../../assets/img/fedbiomed-logo-small.png";

const mapStateToProps = (state) => {
    return {
        user : state.auth
    }
}

const mapDispatchToProps = (dispatch) => {
    return {
        userAutoLogin: (navigate) => dispatch(autoLogin(navigate))
    }
}

export const LoginProtected = connect(mapStateToProps, mapDispatchToProps)( (props) => {

    const dispatch = useDispatch()
    const navigate = useNavigate()
    let user = decodeToken()
    let {userAutoLogin} = props

    if(!getAccessToken()){
        window.location.href = '/login'
    }

    if(user && !props.user.is_auth){
        dispatch(setUser(user))
    }

    React.useEffect(() => {
        userAutoLogin(navigate)
    }, [userAutoLogin])

    // Only fetch this once the user is authenticated, since /api/config/node-environ
    // requires a valid JWT and would otherwise 401 and bounce back to /login.
    const [nodeManagementEnabled, setNodeManagementEnabled] = React.useState(false)
    React.useEffect(() => {
        if (!props.user.is_auth) return
        axios.get(EP_CONFIG_NODE_ENVIRON)
            .then(res => setNodeManagementEnabled(Boolean(res.data?.result?.enable_node_management)))
            .catch(() => {})
    }, [props.user.is_auth])


    // Docked beside the page on large screens, opened from the header on smaller ones
    const [isNavOpen, setIsNavOpen] = React.useState(false)
    const closeNav = () => setIsNavOpen(false)

    if(user) {
        return(
            <React.Fragment>
                <EuiHeader position={'fixed'}>
                    <EuiHeaderSection grow={false}>
                        <EuiHeaderSectionItem>
                            <EuiCollapsibleNav
                                aria-label="Main menu"
                                size={256}
                                isDocked
                                isOpen={isNavOpen}
                                onClose={closeNav}
                                button={
                                    <EuiHeaderSectionItemButton
                                        aria-label="Toggle main menu"
                                        onClick={() => setIsNavOpen(!isNavOpen)}
                                    >
                                        <EuiIcon type="menu" size="m" />
                                    </EuiHeaderSectionItemButton>
                                }
                            >
                                <SideNav onNavigate={closeNav}/>
                            </EuiCollapsibleNav>
                        </EuiHeaderSectionItem>
                        <EuiHeaderSectionItem border="right">
                            <img alt="fedbiomed-logo" src={logo} style={{marginRight:10, width:30}}/>
                            Fed-BioMed
                        </EuiHeaderSectionItem>
                    </EuiHeaderSection>
                    <EuiHeaderSection >
                        <EuiHeaderSectionItem>
                            <HeaderUserMenu name={`${props.user.user_name} - ${props.user.user_surname}`}/>
                        </EuiHeaderSectionItem>
                    </EuiHeaderSection>
                </EuiHeader>
                <div className="layout-wrapper">
                    <div className="main-frame">
                        <div className="router-frame">
                            <div className="inner">
                                <Outlet context={{nodeManagementEnabled}} />
                            </div>
                        </div>
                    </div>
                </div>
            </React.Fragment>
        )

    }else{
        return null
    }

})



export const AdminProtected = (props) => {

    const {role} = useSelector((state) => state.auth, shallowEqual)

    if (role === "Admin"){
        return props.children
    }else{
        return(
            <Navigate to={`${props.redirect_to ? props.redirect_to : '/'}`} />
        )
    }
};


const HeaderUserMenu = (props) => {
  const headerUserPopoverId = useGeneratedHtmlId({
    prefix: 'headerUserPopover',
  });
  const [isOpen, setIsOpen] = React.useState(false);
  const navigate = useNavigate()

  const onMenuButtonClick = () => {
    setIsOpen(!isOpen);
  };

  const closeMenu = () => {
    setIsOpen(false);
  };

  const button = (
    <EuiHeaderSectionItemButton
      aria-controls={headerUserPopoverId}
      aria-expanded={isOpen}
      aria-haspopup="true"
      aria-label="Account menu"
      onClick={onMenuButtonClick}
    >
      <EuiAvatar name={props.name} size="m" />
    </EuiHeaderSectionItemButton>
  );

  return (
    <EuiPopover
      id={headerUserPopoverId}
      button={button}
      isOpen={isOpen}
      anchorPosition="downRight"
      closePopover={closeMenu}
      panelPaddingSize="none"
    >
      <div style={{ width: 300 }}>
        <EuiFlexGroup
          gutterSize="m"
          className="euiHeaderProfile"
          responsive={false}
        >
          <EuiFlexItem grow={false}>
            <EuiAvatar name={props.name} size="xl" />
          </EuiFlexItem>

          <EuiFlexItem>
            <EuiText>
              <p>{props.name}</p>
            </EuiText>
            <EuiSpacer size="m" />
            <EuiFlexGroup>
              <EuiFlexItem>
                <EuiFlexGroup justifyContent="spaceBetween">
                  <EuiFlexItem grow={false}>
                    <EuiLink onClick={() => {navigate('user-account');closeMenu()}}>Account</EuiLink>
                  </EuiFlexItem>

                  <EuiFlexItem grow={false}>
                    <EuiLink onClick={() => {removeToken(navigate);closeMenu()}} >Log out</EuiLink>
                  </EuiFlexItem>
                </EuiFlexGroup>
              </EuiFlexItem>
            </EuiFlexGroup>
          </EuiFlexItem>
        </EuiFlexGroup>
      </div>
    </EuiPopover>
  );
};
